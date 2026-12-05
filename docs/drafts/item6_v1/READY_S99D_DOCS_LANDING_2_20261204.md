# READY: documents landing 2 for section 0b (task s99d-docs-landing-2, 2026-12-04)

Team Alpha agent, documents only. Folder `/mnt/scratch/tfm_worktrees/s99d` (= `~/tfm_worktrees/s99d`), a clone of main at
`5fe26c7`. Nothing was committed or pushed. No relay, GPU, pipeline or test suite ran (no code changed). Nothing was
deleted (one file was moved inside this folder; section 7). No draw value was opened or printed.

Owner ruling carried out, 2026-12-04 19:13 PST, word for word: "#1 yes -follow your recommendation."
(`logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:62`, read-only.)

## Prior record

**1. Searches run** (`git grep -l -F <term> 5fe26c7 -- <scope>`, so this landing's own files are not counted; counts are files):

| Term | CATALOG | TB_RULING_* | TB_RULING_REQUEST_* | PROPOSAL_* | CHAPTER_* | *_AUDIT.md | TODO | BACKLOG | LEADS | exchange/ | drafts/ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `DESIGN_DASHBOARD_MINER` | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 1 |
| `S179` | 1 | 1 | 0 | 3 | 6 | 3 | 1 | 0 | 0 | 11 | 20 |
| `REV6` | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 3 | 6 |
| `_scratch_h4` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `run4-prep-tools` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| `RUN4_LAUNCH_PREP` | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 9 |
| `tfm_only_copy` | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| `MANIFEST.txt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 2 |
| `follow your recommendation` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Also read: the three source reports in full or in the named sections (s98c `READY_C_ROWS_COPY_20261204.md` all;
s98s1 `RECHECK_SECTION3_ABC_20261204.md` all; s98s2 `RECHECK_SECTION3_DEF_AND_4_20261204.md` all; s98a
`READY_C15_LANDING_CHECK_20261204.md` sections 1, 2.2, 5, 6, 7, 8); the guard's evidence `c15_evidence/real_run_todo_only.txt`;
`scripts/owner_land.py:1-60`, `:625`; `scripts/todo_landing_check.py` (C1-C6 docstring and `main`); section 0b and the rows of
sections 3 to 6 named below.

**2. Documents that already decide or record the subject**
- `docs/TODO_CONSOLIDATED.md` section 0b (`:111`-`:258` after this edit), its rule paragraph for group C (copy, check, land, or an
  owner decision that it stays off main).
- Owner ruling 19:13 (above), which replaces s98c's full-copy plan with reports plus one manifest per folder.
- `docs/drafts/item6_v1/AUDIT_UNLANDED_WORKTREES_20261204.md`, `AUDIT_PASS2_FILES_20261204.md` (F4 `:236`, `_land_*` `:188`).
- `docs/CHAPTER_11_AUDIT.md:366` and `docs/drafts/console_v1/O0_RECONCILIATION_20261130.md` R7 (the dashboard design, cited).
- `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:322-325`; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md` (S179).
- `docs/CLAUDE_CODE_REPORT_RUN4_LAUNCH_PREP.md` is on main (landed `0e13dd6`); the copy in `TW/run4-prep-tools` differs (C31).

**3. Labels**

| Item | Label |
|---|---|
| C1-C12, C22 status notes; reports and manifests | ALREADY RECORDED (rows C1-C12, C22; the owner's 19:13 ruling sets the form) |
| A24 dashboard design and brief | NEW as a row (recheck s98s2 N1); the documents are ALREADY RECORDED as citations |
| C25 scraper REV6 | NEW as a row; ALREADY RECORDED in §3(b) "Scraper / 6-P2" (`:355` at `5fe26c7`) |
| C26-C61 (agent records, loose folders, `_land_*`, audit-classed folders, main-checkout files, in-flight row, lead's read) | NEW as rows; the folders are ALREADY RECORDED by the audits as ranges, globs or classes (C15 guard report sections 5, 6) |
| S179 KPI row restored to §3(b) | ALREADY RECORDED (§4 row said it moved to (b), 2026-12-01); the restoration is NEW |
| 17 rows to §6, 2 to §5 | ALREADY RECORDED (each row's own bracket; rechecks) |
| Manifests in two tiers (section 3 below) | CHANGES A RULING in part: the 19:13 recommendation said one manifest "listing every file"; the on-main manifest lists folders of 200 or more entries as one line each, with the per-file list kept off git. The owner decides (question 1) |
| 64,344 files in none of git, the 12-04 copy and the state backup (section 4) | NEW measurement |
| The guard cannot name a scan root's own loose files by path (section 6) | NEW finding about the s98a build |

**4. Not searched:** the Zeus host, ser8, the rigs, `.127`, the private repository's and the state-backup repository's history
(only the state backup's HEAD tree was read, for blob ids), project files outside the repository, Google Drive. Content of
`data/` folders, NPZ, model, database, `.git` and draw files was hashed, never opened or read.

## 1. What changed

**`docs/TODO_CONSOLIDATED.md`** (base `5fe26c7`; `python3 scripts/todo_landing_check.py`: "pass against base HEAD"):
1. New header paragraph "**Section 0b updated 2026-12-04 evening (second)**", quoting the 19:13 ruling.
2. Rows C1-C12 and C22: a dated note each (reports on main, manifest names, entry, file and backup counts; C7 `s43r` and C9
   `s56y` logs manifest only; C12 surveys landed as records; C22 `_records/` and `_review/` manifest only, text private).
3. New row A24 (web dashboard RANGE-MINER integration, Phase A design and brief, landed unchanged into `docs/drafts/dashboard_v1/`;
   owner question: is Phase B wanted).
4. New rows C25 to C61: C25 scraper REV6 draft; C26, C27 agent run records (API, SUB top levels); C28 TW top-level files; C29 the
   postland tree with `daily3*.json`; C30 `TW/miner-stall-tools`; C31 the lead's open read of `TW/_scratch_h4/selfplay_orchestrator.py`
   and `TW/run4-prep-tools` (status LEAD READING); C32-C55 one row per loose scratch folder (`TW/_briefs`, `_scratch_s90dx`,
   `_tmp_s13b`, `_scratch_a3v4`, `SUB/20261128-s6b_mutants`, `s11a_scratch`, `s11b_scratch`, `s11c_out` to `s11g_out`, `s47h_lanes`,
   `s47h_export`, `s53f_lanes`, `s6e_scratch`, `s6g_scratch`, `s6h_scratch`, `s6i_scratch`, `s6j_scratch`, `s7a_scratch`, `s7b_scratch`,
   `s7c_scratch`, `w2gate_runs`); C56 the 36 `TW/_land_*` folders by name; C57 the 74 audit-classed SUB worktrees by full name; C58
   the 38 API worktrees; C59 five TW worktrees; C60 three ignored evidence files in the main checkout; C61 today's in-flight folders
   (`s97a`, `s97d`, `s97x` and its five nested attack trees, `s98a`, `s98c`, `s98c_tools`, `s98p`, `s98s1`, `s98s2`, `s98t`, `s99d`,
   `s99f`): "in-flight work of 2026-12-04, lands or is retired with its item". Every new row except C61 carries the not-placed note.
5. C14 (keep `ch14-diag`, `e2e-vote`), C15 (guard built, not landed; the guard's own status text), C20 (`~/dashboard_work`,
   `~/attempt6_riglogs_20260815`, `~/d6_release_grade_20260729` named, with sizes): dated notes.
6. Section 3(b): the S179 KPI governance row restored (s98s2 text).
7. Moved with a dated note to section 6: the rows at `56c5ee7` lines :298, :305, :310, :312, :318, :336, :337, :352, :353, :359,
   :362, :373 (s98s1 section 4.1), :386, :431 (s98s2), and from section 4 :493 (settled; the open item is the restored §3(b) row),
   :497 (tested by `tests/test_c13_lineage_ll13.py`), :498 (it is §0 item 5). Each keeps every cell (the dropped "Waits on" and
   "Blocks" cells are quoted in the note). **Deviation:** :299 and :301 say DROPPED and the 2026-12-01 recount counts them
   SUPERSEDED, so they went to section 5, not 6.
8. Stale anchors fixed (old anchor kept as "was ..."): s98s1 :315, :328, :329, :331, :334, :342, :343, :346, :347; s98s2 :379, :383,
   :384, :387, :389, :406, :423, :432, :438, :496. Stale statuses noted: :339 (one real-data cycle exists), :447 (Lane 1 built),
   :425 (PARTLY), :426, :492, :413 and :501 (A24).
9. 101 rows the rechecks list as unplaced, plus the restored KPI row, carry "[not placed, placement pending (lead, 2026-12-04)]".
   No row was placed in the build order. Section 1 was not recounted.

**Documents landed unchanged** (64 cited reports, 2 dashboard documents, 2 rechecks) and **13 manifests** (table in section 5).

## 2. Which reports were brought over, and why

Start: the 100 `.md` files in s98c's MANIFEST lines marked COPY (`_tools_s99d/md_candidates.tsv`). Each base name (then its stem
without the date) was searched with `git grep -l -F` over main's `docs`, `tests`, `*.py`, `*.md` (`_tools_s99d/md_cited.tsv`).
- Landed: every cited one, plus all C9 READY/ATTACK/PROOF files (the row cites "every READY and ATTACK"; 11 had no grep hit).
- Not landed, manifest only: C22 `_records/` and `_review/` (23, private by the task); `PM_RECORD_INDEX_20261123.md` (held off main by
  the owner, row A8); generic names whose hits were other files (`SUMMARY.md` x2, `TABLE.md`, `enc_table.md` x3,
  `runI_frame_plan_087bc36/PLAN.md`); uncited C22 files (`READY_ITEM4_STAGING`, `RIG_TEST_READINESS`, `RUNBOOK_RUN_I_087bc36`,
  `ADM_SWITCH_DATE`, `RIG_DAY_OWNER_STEPS`; the last is "not cited" per `AUDIT_PASS2_FILES_20261204.md:186`).
- Each landed file was copied from its **source folder** (not from s98c's copy) and its sha256 checked against the inventory and
  against s98c's record (`build_manifests.py` asserts both). Scanned for keys and tokens (`PRIVATE KEY`, `sk-ant-`, `ghp_`, `AKIA`,
  `xox[bp]-`, `password=`) and for public IPv4 addresses: none. `git check-ignore --no-index` on every landing path: none ignored.

## 3. The manifests (and a deviation the owner must see)

Inventory (`_tools_s99d/inventory.py`, read-only, all cores): every row folder s98c used (same globs, resolved list in each
manifest header), every file the folder's own git does not track (untracked and ignored, nested repositories and ignored folders
walked in full), every file of a non-git folder, and the top-level files of `/mnt/scratch` for C22. 936,510 entries.

Where each file is kept was checked by content, not path: **git** (its blob id is in this repository's history, any ref);
**copy** (its sha256 is somewhere in `~/tfm_only_copy_20261204/`, all 462,324 files hashed here, matching row C24's count);
**state** (its blob id is in the 2-hourly state backup's HEAD tree, `~/tfm_state_backup`, HEAD `deeee419d7dc`); **dup** (same sha256 at
another inventoried path); **src** (always).

**Size, and the deviation.** One per-file line for all 936,510 entries makes 240 MB of manifests; `step06_v1` alone is
92 MB (GitHub refuses files over 100 MB, and main is mirrored publicly). That defeats "bulk off git". So the on-main `MANIFEST.txt`
lists files one by one except folders at depth 2 or more below their source folder that hold 200 or more entries and no landed
file: those are one "folder" line each (entry count, bytes, counts of git/copy/state/dup/none, and as sha256 the sha256 of that
folder's per-file lines). The per-file lines for every entry are in `TW/s99d/_manifests_full/<folder>/MANIFEST_FULL.txt`, off git,
and each on-main header names that file with its line count and sha256. On-main manifests total 4.7 MB (largest 2.96 MB).
If the owner wants the literal reading, the full lists can land instead (question 1).

## 4. Measured: where the C-row files are kept

| Row | entries | file | symlink | special | main | git | copy | state | dup | unbacked | srconly | MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | 2,958 | 2,958 | 0 | 0 | 6 | 216 | 1,646 | 1,635 | 2,184 | 179 | 179 | 74.3 |
| C2 | 52,471 | 3,588 | 48,883 | 0 | 7 | 1,880 | 1,271 | 1,350 | 3,087 | 2 | 2 | 71.6 |
| C3 | 785 | 755 | 30 | 0 | 3 | 196 | 337 | 269 | 339 | 147 | 104 | 18.0 |
| C4 | 65,721 | 64,417 | 1,304 | 0 | 1 | 22,674 | 37,051 | 3,625 | 53,816 | 4,663 | 3,319 | 7,014.8 |
| C5 | 32 | 32 | 0 | 0 | 0 | 3 | 0 | 31 | 3 | 1 | 1 | 0.3 |
| C6 | 9 | 9 | 0 | 0 | 9 | 1 | 0 | 9 | 1 | 0 | 0 | 0.2 |
| C7 | 352,415 | 217,517 | 134,898 | 0 | 2 | 197,208 | 13,788 | 23,532 | 211,316 | 5,468 | 2,629 | 3,993.4 |
| C8 | 5,406 | 2,741 | 2,665 | 0 | 2 | 1,086 | 1,407 | 1,401 | 2,292 | 20 | 20 | 64.3 |
| C9 | 236,415 | 235,940 | 462 | 13 | 25 | 142,857 | 63,067 | 54,655 | 215,013 | 28,684 | 16,162 | 4,540.8 |
| C10 | 2 | 2 | 0 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0.1 |
| C11 | 39 | 39 | 0 | 0 | 0 | 1 | 30 | 39 | 1 | 0 | 0 | 0.5 |
| C12 | 59,769 | 28,226 | 31,543 | 0 | 6 | 1,830 | 16,943 | 2,404 | 10,889 | 8,491 | 6,753 | 2,106.3 |
| C22 | 160,488 | 157,684 | 2,804 | 0 | 1 | 111,538 | 29,221 | 31,071 | 134,281 | 16,689 | 990 | 10,025.4 |
| total | 936,510 | 713,908 | 222,589 | 13 | 64 | 479,490 | 164,761 | 120,023 | 633,222 | 64,344 | 30,159 | 27,910.1 |

"main" = landed now. "unbacked" = in none of git, copy, state (landed files excluded); "srconly" = unbacked and no duplicate at
another inventoried path. Symlinks and special files are not counted in the backup columns.

**64,344 files of these rows are in none of the three backups; 30,159 of them have no duplicate anywhere in this inventory.** Where
they sit (from the full lists): C9 the `logs/s48h`, `s51f`, `s54f`, `s58h` lanes and `s56y/both` (test lane outputs); C22 the
`.git/objects` of the clones `s91/beta-s90d`, `s92/fix-s90d`, `s92/beta-r2` (loose git objects; their content is likely in this
repository's objects in another form, UNVERIFIED); C12 `TW/e2e-map/data/` run outputs; C4 `data/w1_build`, `data/w2_build`; C7
`logs/s43r/startstate`, `logs/s43x/proof`, `logs/s45f/suites`. They may have copies outside the inventory (the 12-04 copy left out
files with another copy on the box): UNVERIFIED. They stay in their source folders; nothing was moved or deleted. This is a status
for the owner's backup decision (C24), not a verdict on their worth.

13 named pipes (C9 lane folders) were listed and not opened. The first inventory run blocked on them and was stopped; the rerun
lists them as kind "special".

## 5. Every file in the landing, with source and sha256

| # | Path (new unless marked) | Row | Source | sha256 (landing copy = source, checked) |
|---|---|---|---|---|
| 1 | `docs/TODO_CONSOLIDATED.md` (modified) | — | edited by s99d from `5fe26c7` | `565f2e91160ec6d86961ece8522ba868d344cf7503a24db753c54b591c0fd66b` |
| 2 | `docs/drafts/dashboard_v1/CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md` | A24 | `~/dashboard_work/CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md` | `8b3bb6fc1c0b6ba389291d59039886184ca2c27d96c76f7f66270ecd6b6c1c18` |
| 3 | `docs/drafts/dashboard_v1/DESIGN_DASHBOARD_MINER_v1.md` | A24 | `~/dashboard_work/DESIGN_DASHBOARD_MINER_v1.md` | `d01353afac9c9e8f90b57bbb633a491c0b54d0b4486dc1540f314f7ee9439627` |
| 4 | `docs/drafts/grading_v1/ATTACK2_GRADING_20261128.md` | C1 | `SUB/20261128-204153-s11f_gradeattack2/docs/drafts/grading_v1/ATTACK2_GRADING_20261128.md` | `e95d3b9c774c0e9acffc4158be5a77c2905d5b97703ef21a9cad42f623e929ac` |
| 5 | `docs/drafts/grading_v1/ATTACK3_GRADING_20261129.md` | C1 | `SUB/20261129-082858-s11j_gradeattack3/docs/drafts/grading_v1/ATTACK3_GRADING_20261129.md` | `ae7c7cbd031e8421cb42603da2c848c47ee404d639d14addf3f8c1ab0baf54d5` |
| 6 | `docs/drafts/grading_v1/ATTACK_GRADING_20261128.md` | C1 | `SUB/20261128-183614-s11d_gradeattack/docs/drafts/grading_v1/ATTACK_GRADING_20261128.md` | `4fe5c689ac51d77929682eadae563437a1f8bb8ff34b121f6c56ed67c0b404a2` |
| 7 | `docs/drafts/grading_v1/ATTACK_GRADING_FIX5_20261129.md` | C1 | `SUB/20261129-200943-s17b_gradeattack/docs/drafts/grading_v1/ATTACK_GRADING_FIX5_20261129.md` | `9e767435d751ebad70cd9fd1983408d308563825b1c71611212016858d62db72` |
| 8 | `docs/drafts/grading_v1/ATTACK_GRADING_FIX6_20261130.md` | C1 | `SUB/20261130-003059-s17d_fix6attack/docs/drafts/grading_v1/ATTACK_GRADING_FIX6_20261130.md` | `95aa48a08df0ae636e41fe2c884f538c27107dba1b014231c6f2e5d1090b35a9` |
| 9 | `docs/drafts/grading_v1/MANIFEST.txt` | C rows | made by s99d: 889 lines (2 folder lines); full list `TW/s99d/_manifests_full/grading_v1/MANIFEST_FULL.txt`, 2990 lines, sha256 `beb836e03c902b9e` | `10a0c02ded528f0584fc93bf1d5011931687a4553b4e26f8e9634e9d5af8d334` |
| 10 | `docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md` | C1 | `SUB/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md` | `9d100de93b48f639bfb43790455c1a625da13e2accf1214fb8fcba7c4b46b1d8` |
| 11 | `docs/drafts/hash_policy_v1/ATTACK_HASH_B1_B6_20261202.md` | C9 | `SUB/20261202-111657-s50x_hashattack1/docs/drafts/hash_policy_v1/ATTACK_HASH_B1_B6_20261202.md` | `15548a6de63f22574eb3263c1cdecd9c6eddd27e6ea54be8e3bde5d9052142bb` |
| 12 | `docs/drafts/hash_policy_v1/ATTACK_HASH_B7_B9_B10_B11_V2_20261202.md` | C9 | `SUB/20261202-114945-s52x_hashattackv2/docs/drafts/hash_policy_v1/ATTACK_HASH_B7_B9_B10_B11_V2_20261202.md` | `b409ef0e645695125cb54eb95fb0617a9560331fe9541e1d4811bc72e3fca2b3` |
| 13 | `docs/drafts/hash_policy_v1/ATTACK_HASH_FIXUPS_20261202.md` | C9 | `SUB/20261202-124401-s56y_hashfixattack/docs/drafts/hash_policy_v1/ATTACK_HASH_FIXUPS_20261202.md` | `4d7be975acb0846ab54915d17fbafbb17b391b3263e1d4862153c9d39833d512` |
| 14 | `docs/drafts/hash_policy_v1/MANIFEST.txt` | C rows | made by s99d: 2448 lines (22 folder lines); full list `TW/s99d/_manifests_full/hash_policy_v1/MANIFEST_FULL.txt`, 236409 lines, sha256 `9e456461e18dd59f` | `283d6308c608d5bd2afafc6153732b1ae139b42fe42d962fe35d69be9085982c` |
| 15 | `docs/drafts/hash_policy_v1/READY_HASH_B1_B6_20261202.md` | C9 | `SUB/20261202-094824-s47h_hashfields/docs/drafts/hash_policy_v1/READY_HASH_B1_B6_20261202.md` | `ec5d590ce8526b32883860cd12da3f119226041f9af8933cff114bd406df92e9` |
| 16 | `docs/drafts/hash_policy_v1/READY_HASH_B1_B6_V2_20261202.md` | C9 | `SUB/20261202-115658-s53f_hashfix1/docs/drafts/hash_policy_v1/READY_HASH_B1_B6_V2_20261202.md` | `773dfafde229ab79358d15a2ad8cf32dd5be8b577d6c5612649da9cf71730490` |
| 17 | `docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_20261202.md` | C9 | `SUB/20261202-095605-s48h_hashfields2/docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_20261202.md` | `68289afb08bb728a4dfa6970558c0e24768c84aff0d01b42b2fc5ebb435fa296` |
| 18 | `docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_V2_20261202.md` | C9 | `SUB/20261202-111816-s51f_hashfix2/docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_V2_20261202.md` | `962c3a587e92dc1c7768127b37b99cd9979ca307d0d8645efb82ea318f0969bc` |
| 19 | `docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_V3_20261202.md` | C9 | `SUB/20261202-121138-s54f_hashfix3/docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_V3_20261202.md` | `53f9df78a2324a071b6c7e0dafb5ece7d940203fc7c2c66d127a49d76ec76d50` |
| 20 | `docs/drafts/hash_policy_v1/READY_HASH_POLICY_COMBINED_20261202.md` | C9 | `SUB/20261202-131235-s58h_hashcombine/docs/drafts/hash_policy_v1/READY_HASH_POLICY_COMBINED_20261202.md` | `548e205b612e5302085c8d2363019f1753c63e2cd706d1f1948dc41bc3533703` |
| 21 | `docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md` | C9 | `SUB/20261202-075543-s44h_hashsurvey/docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md` | `47eb04d5e4e35b319ff2cf638de1a4b2558c68ab2f55ca7ce61d808524b37efd` |
| 22 | `docs/drafts/hash_policy_v1/final71/PROOF_HASH_FINAL_71fc169_20261203.md` | C9 | `API/20261203-011900-s72p_hashfinalproof/docs/drafts/hash_policy_v1/final71/PROOF_HASH_FINAL_71fc169_20261203.md` | `a8dcdd29c2c8f6a5b283b662d3f7909a08944748738aff1a3b6fa0aa77c00150` |
| 23 | `docs/drafts/hash_policy_v1/land71/PROOF_HASH_LAND_71fc169_20261202.md` | C9 | `API/20261202-235539-s70p_hashland71proof/docs/drafts/hash_policy_v1/land71/PROOF_HASH_LAND_71fc169_20261202.md` | `314da8dfa1014101540a25ff15caa0aab4d20de6dbd73f091f2a7ee96c71a4cf` |
| 24 | `docs/drafts/hash_policy_v1/r2attack/ATTACK_HASH_R2_FIX_20261202.md` | C9 | `API/20261202-212605-s66x_hashr2attack/docs/drafts/hash_policy_v1/r2attack/ATTACK_HASH_R2_FIX_20261202.md` | `d644fb2a47ab22401edd7d0a9bbc36329afb68a21ffeccb39a73eb1420b82920` |
| 25 | `docs/drafts/hash_policy_v1/r2fix/READY_HASH_R2_FIX_20261202.md` | C9 | `API/20261202-194453-s64f_hashr2fix/docs/drafts/hash_policy_v1/r2fix/READY_HASH_R2_FIX_20261202.md` | `abed730c2f7f610791efd6a3415bcb8f2268cfe8866ca50ca127cde8c9d61957` |
| 26 | `docs/drafts/hash_policy_v1/r3attack/ATTACK_HASH_R3_FIX_20261202.md` | C9 | `API/20261202-224305-s68x_hashr3attack/docs/drafts/hash_policy_v1/r3attack/ATTACK_HASH_R3_FIX_20261202.md` | `ade4e9231eea02158d0a35e52cb3a8feca3e5a5ff8a3224febad8edb0565f170` |
| 27 | `docs/drafts/hash_policy_v1/r3fix/READY_HASH_R3_FIX_20261202.md` | C9 | `API/20261202-214133-s67f_hashr3fix/docs/drafts/hash_policy_v1/r3fix/READY_HASH_R3_FIX_20261202.md` | `f95c27b92f62f3c0015313f8a75ef43c0d59323e3c99b58437d975edcd070b13` |
| 28 | `docs/drafts/hash_policy_v1/r4attack/ATTACK_HASH_R4_FIX_20261202.md` | C9 | `API/20261202-235537-s70x_hashr4attack/docs/drafts/hash_policy_v1/r4attack/ATTACK_HASH_R4_FIX_20261202.md` | `ddf1c03bfc5e49e49b9ea441ee7dd725faf05df45dd48c11a8260865d1b290b1` |
| 29 | `docs/drafts/hash_policy_v1/r4fix/READY_HASH_R4_FIX_20261202.md` | C9 | `API/20261202-231024-s69f_hashr4fix/docs/drafts/hash_policy_v1/r4fix/READY_HASH_R4_FIX_20261202.md` | `ab27eb773e340930d9a16ec6446377e2fd3c313c009d3678c6b55491988b12ee` |
| 30 | `docs/drafts/hash_policy_v1/r5fix/READY_HASH_R5_FIX_20261203.md` | C9 | `API/20261203-002822-s71f_hashr5fix/docs/drafts/hash_policy_v1/r5fix/READY_HASH_R5_FIX_20261203.md` | `7fe49bcd21ccb9f5e791b654ca55628cd238bc7b8482b23a7142d117b6b7f6cf` |
| 31 | `docs/drafts/item4_v1/ATTACK_ITEM4C_20261129.md` | C2 | `SUB/20261129-225644-s12n_item4cattack/docs/drafts/item4_v1/ATTACK_ITEM4C_20261129.md` | `ae4c29e4a6c59123db4bdab75971e39ccf2f8134aa214d30369b7b6acb8cbe69` |
| 32 | `docs/drafts/item4_v1/ATTACK_ITEM4C_FIX1_20261130.md` | C2 | `SUB/20261130-060437-s12q_4cattack/docs/drafts/item4_v1/ATTACK_ITEM4C_FIX1_20261130.md` | `0bf3e1b89e9ede7476ead6785e71ba12e75fef504869c76bf088e24c6f0a5ec5` |
| 33 | `docs/drafts/item4_v1/ATTACK_ITEM4_20261128.md` | C2 | `SUB/20261128-213853-s12d_item4attack/docs/drafts/item4_v1/ATTACK_ITEM4_20261128.md` | `05f825cbe96d13c8a84212be816a7bdce97fd8c45ca0517db5f481e50f0ab4e6` |
| 34 | `docs/drafts/item4_v1/MANIFEST.txt` | C rows | made by s99d: 376 lines (3 folder lines); full list `TW/s99d/_manifests_full/item4_v1/MANIFEST_FULL.txt`, 52471 lines, sha256 `a4199828d6285ab0` | `0d440dcc741118d9183949b8ea11f42052b536fb12bee79e3e38c57558723d7f` |
| 35 | `docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md` | C2 | `SUB/20261128-163254-s10a_item4/docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md` | `3e11e03e264846f00ff74f35568460a4c9b752c9d09c2d132a5ecafc105ecf71` |
| 36 | `docs/drafts/item4_v1/READY_ITEM4C_20261129.md` | C2 | `SUB/20261129-200945-s12m_item4c/docs/drafts/item4_v1/READY_ITEM4C_20261129.md` | `173926be5428a7421bddac4582cd5eef6d5e43278590057b54f5585628b00586` |
| 37 | `docs/drafts/item4_v1/READY_ITEM4C_FIX1_20261129.md` | C2 | `SUB/20261129-231417-s12o_item4cfix1/docs/drafts/item4_v1/READY_ITEM4C_FIX1_20261129.md` | `071cc18f5f94dab5a78d00e907f866f6b58e5a3b24149953657d30764a5eeaa9` |
| 38 | `docs/drafts/item4_v1/READY_ITEM4C_PORT_20261130.md` | C2 | `SUB/20261130-060437-s12p_4cport/docs/drafts/item4_v1/READY_ITEM4C_PORT_20261130.md` | `f2c90f5cc66847a75c76333b999538c603d1fa4f2c32e08ff3667ab66a008526` |
| 39 | `docs/drafts/item6_v1/ATTACK_ITEM6_V2_20261130.md` | C6 | `SUB/20261130-215615-s26c_item6attack/docs/drafts/item6_v1/ATTACK_ITEM6_V2_20261130.md` | `69cdb9caa5b4e77135fa554bc9b7f5aaf0fbdf5c7d70b33c2a5bcfd04e8474de` |
| 40 | `docs/drafts/item6_v1/ATTACK_ITEM6_V3_20261130.md` | C6 | `SUB/20261130-224648-s26e_item6reattack/docs/drafts/item6_v1/ATTACK_ITEM6_V3_20261130.md` | `4781b3b9db725f50456fa0c5090087ef463ed58edb9be2ce807f19ed277eb4ef` |
| 41 | `docs/drafts/item6_v1/ATTACK_ITEM6_V4_20261130.md` | C6 | `SUB/20261130-234147-s26g_item6reattack2/docs/drafts/item6_v1/ATTACK_ITEM6_V4_20261130.md` | `e1e13802df05307f522847aee1733b99120c9518c46018b0a9d337449dfdde20` |
| 42 | `docs/drafts/item6_v1/ITEM6_PREP_20261130.md` | C6 | `SUB/20261130-100421-s21a_item6prep/docs/drafts/item6_v1/ITEM6_PREP_20261130.md` | `8b62afa2361f429e38435c38933ec179adec11f47b128a9e7afe5fbcd4ec67b2` |
| 43 | `docs/drafts/item6_v1/MANIFEST.txt` | C rows | made by s99d: 44 lines (0 folder lines); full list `TW/s99d/_manifests_full/item6_v1/MANIFEST_FULL.txt`, 44 lines, sha256 `6041d0829b7aefa0` | `b6742fd0d3ab51a0eb0d80b1ddf293fa7f214c7dc69aa62a8d5dfcfd909a2944` |
| 44 | `docs/drafts/item6_v1/RECHECK_SECTION3_ABC_20261204.md` | §3/§4 rechecks | `TW/s98s1/docs/drafts/item6_v1/RECHECK_SECTION3_ABC_20261204.md` | `bec8f4714d6d66bd67762c2f8a5ec88de0c9ae8003754c331bcd1963ea5c032b` |
| 45 | `docs/drafts/item6_v1/RECHECK_SECTION3_DEF_AND_4_20261204.md` | §3/§4 rechecks | `TW/s98s2/docs/drafts/item6_v1/RECHECK_SECTION3_DEF_AND_4_20261204.md` | `303279d06877ee71b78b2600c4a7284378ce7d1ff4fcdf5cad8388ae523d4230` |
| 46 | `docs/drafts/item6_v1/X-ITEM6-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md` | C6 | `SUB/20261130-100421-s21a_item6prep/docs/drafts/item6_v1/X-ITEM6-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md` | `40da348475cf69290ea13cc51b6e72e90b57c804f146246df1acf71440caf441` |
| 47 | `docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.from_s83b_stalechunkf.md` | C8 | `API/20261203-123434-s83b_stalechunkf/docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md` | `b6a18ab533a520ec08ecba0d372a49c39931ef943f4bd1e9e2f334016b6bfffc` |
| 48 | `docs/drafts/item7_v1/MANIFEST.txt` | C rows | made by s99d: 415 lines (2 folder lines); full list `TW/s99d/_manifests_full/item7_v1/MANIFEST_FULL.txt`, 5407 lines, sha256 `545b7d1ab85de578` | `c94c98d4e61909d8e97a092c16fe6223e4c84aeb8ec66e73d4c361299a228dfb` |
| 49 | `docs/drafts/item7_v1/PRIOR_RECORD_ITEM7_20261130.md` | C6 | `SUB/20261130-150458-s23p_item7prior/docs/drafts/item7_v1/PRIOR_RECORD_ITEM7_20261130.md` | `87ae75572a5767f91999c09c2e122811144dbeb968aa735fa8f929e7af252352` |
| 50 | `docs/drafts/item7_v1/READY_STEP3_STALE_CHUNK_FIX_20261203.from_s83b_stalechunkf.md` | C8 | `API/20261203-123434-s83b_stalechunkf/docs/drafts/item7_v1/READY_STEP3_STALE_CHUNK_FIX_20261203.md` | `bf680ec77baff2583479d5254908c86774236bccd4b8d7bb40dd1e3c9cd3d62f` |
| 51 | `docs/drafts/learning_loop_overview_v1/MANIFEST.txt` | C rows | made by s99d: 2 lines (0 folder lines); full list `TW/s99d/_manifests_full/learning_loop_overview_v1/MANIFEST_FULL.txt`, 2 lines, sha256 `c0ec578588c9ee34` | `11f88c9f62a5ec4aa7804e21995e9adadf98782653b016511a6391b7bcb56993` |
| 52 | `docs/drafts/learning_loop_overview_v1/OVERVIEW_CLAIMS_AND_STRUCTURE_20261128.md` | C10 | `SUB/20261128-144722-s8b_overviewclaims/docs/drafts/learning_loop_overview_v1/OVERVIEW_CLAIMS_AND_STRUCTURE_20261128.md` | `88a44dc06b000ada88fea9b059ddc3c4adc4c1a5ce34887885b82db2970373ea` |
| 53 | `docs/drafts/learning_loop_overview_v1/RECONCILE_MAP_V1_2_20261128.md` | C10 | `SUB/20261128-144722-s8a_mapreconcile/docs/drafts/learning_loop_overview_v1/RECONCILE_MAP_V1_2_20261128.md` | `3f6ec46f998e19e276f5173f25789e4482e3535a0c3950ea4f85d5b169791864` |
| 54 | `docs/drafts/loop_v1/MANIFEST.txt` | C rows | made by s99d: 2258 lines (31 folder lines); full list `TW/s99d/_manifests_full/loop_v1/MANIFEST_FULL.txt`, 59770 lines, sha256 `aef95575dac7efbc` | `1180c35a4e36f4e41e42c85b6e89e7021836e55a784541a6da8e193e2b5ce14d` |
| 55 | `docs/drafts/loop_v1/PLAN_ITEM6_LOOP_WIRING_20261129.md` | C6 | `SUB/20261129-105544-s15a_plan_item6/docs/drafts/loop_v1/PLAN_ITEM6_LOOP_WIRING_20261129.md` | `3a74f8c49bae348cbdefc7056d406b8988ddea53cbcd453ea71791b65772ab4b` |
| 56 | `docs/drafts/loop_v1/PLAN_LAND_LL7_LL8_20261125.md` | C12 | `TW/ll6-land/docs/drafts/loop_v1/PLAN_LAND_LL7_LL8_20261125.md` | `1abf1284fd6bcba68094a9a213cca662ff6833cf07e4ec6c7742e53cd54d364f` |
| 57 | `docs/drafts/loop_v1/SURVEY_CH14_LEARN_20261125.md` | C12 | `TW/e2e-map/docs/drafts/loop_v1/SURVEY_CH14_LEARN_20261125.md` | `d4b56737eb3a2854171ea5bb008fdf5ce44c98018af71bc7f4e90e30aab67d75` |
| 58 | `docs/drafts/loop_v1/SURVEY_ITEM5_BRANCHES_20261125.md` | C12 | `TW/e2e-map/docs/drafts/loop_v1/SURVEY_ITEM5_BRANCHES_20261125.md` | `04268c0a9d9745d1050530f21014ae80bd41c465540ea451532bd1f2f5034a56` |
| 59 | `docs/drafts/loop_v1/X-LL-SWITCHES_R2_ALPHA_CLOSING_NOTE.md` | C12 | `TW/e2e-map/docs/drafts/loop_v1/X-LL-SWITCHES_R2_ALPHA_CLOSING_NOTE.md` | `90b271d63bd0802fc261852b3ea399b2f6ec7a387096c3685323cac03250e6d5` |
| 60 | `docs/drafts/loop_v1/X-LL6-BUNDLE_R2_ALPHA_CLOSING_NOTE.md` | C12 | `TW/ll6-land/docs/drafts/loop_v1/X-LL6-BUNDLE_R2_ALPHA_CLOSING_NOTE.md` | `e4f3d4630a85c27a3c35645f6f47d9d742f880695b8ce91185bdb8f411aab59f` |
| 61 | `docs/drafts/loop_v1/X-LL6-BUNDLE_R2_ALPHA_REPLY.md` | C12 | `TW/ll6-land/docs/drafts/loop_v1/X-LL6-BUNDLE_R2_ALPHA_REPLY.md` | `8a0c45f1b3cda3eb613ebeb71200e496f6f2616d7bd095e8e0506b2a9f31588a` |
| 62 | `docs/drafts/proof_20261202/ATTACK_LAST_FIXUPS_20261202.md` | C9 | `SUB/20261202-141229-s60x_lastattack/docs/drafts/proof_20261202/ATTACK_LAST_FIXUPS_20261202.md` | `e9b2ba4edb14b5b528e85d61f35367de482685ad1cfba23d3850432ba8729213` |
| 63 | `docs/drafts/proof_20261202/MANIFEST.txt` | C rows | made by s99d: 6 lines (0 folder lines); full list `TW/s99d/_manifests_full/proof_20261202/MANIFEST_FULL.txt`, 6 lines, sha256 `bfd3e94df25e0be5` | `9fa441d343017bae184599cbbdea861bb6ef456cbe8ef585e7f3b7cd7d019420` |
| 64 | `docs/drafts/proof_20261202/PROOF_STEP23_AND_HASH_20261202.md` | C9 | `SUB/20261202-141227-s60p_freshproof/docs/drafts/proof_20261202/PROOF_STEP23_AND_HASH_20261202.md` | `05275c24445934c37c9c736d9b6d618e242e6b7612951ed34c645dd8185d6fac` |
| 65 | `docs/drafts/proof_20261202/evidence_s60x/part2/PART2_FINDINGS.md` | C9 | `SUB/20261202-141229-s60x_lastattack/docs/drafts/proof_20261202/evidence_s60x/part2/PART2_FINDINGS.md` | `fa209b38c99f4450e6a6fa088809c05ffe839894d89552c0132ad9ed5070ca46` |
| 66 | `docs/drafts/proof_20261202/fixup_v1/ATTACK_FIXUP_R1_R2_20261202.md` | C9 | `API/20261202-172422-s62x_fixupattack/docs/drafts/proof_20261202/fixup_v1/ATTACK_FIXUP_R1_R2_20261202.md` | `36f3929a6850c2dfc6bbf6fb95e6a5212371c50d672492ad059aeb957169040f` |
| 67 | `docs/drafts/proof_20261202/fixup_v1/PROOF_FIXUP_RERUN_20261202.md` | C9 | `API/20261202-172424-s62p_fixupproof/docs/drafts/proof_20261202/fixup_v1/PROOF_FIXUP_RERUN_20261202.md` | `e87f222b0bc9043f16daef890d3ae046d24acf7a69995b5629382435cf2b33fa` |
| 68 | `docs/drafts/proof_20261202/fixup_v1/READY_PROOF_FIXUP_R1_R2_20261202.md` | C9 | `API/20261202-165612-s62f_prooffixup/docs/drafts/proof_20261202/fixup_v1/READY_PROOF_FIXUP_R1_R2_20261202.md` | `a63df0153310a18b78262612dea6f24d22143441f8e8939507ef0b352fb08972` |
| 69 | `docs/drafts/scratch_records_v1/MANIFEST.txt` | C rows | made by s99d: 14231 lines (64 folder lines); full list `TW/s99d/_manifests_full/scratch_records_v1/MANIFEST_FULL.txt`, 160488 lines, sha256 `1e822b92f189f3e3` | `36dace984ade9db8e4d9fe2134a122fcf34389c899fec342e05a5b096c745b13` |
| 70 | `docs/drafts/scratch_records_v1/_staging/ll78/PLAN_LAND_LL7_LL8_20261126.md` | C22 | `TW/_staging/ll78/PLAN_LAND_LL7_LL8_20261126.md` | `09c27da40d8d3ed395387adf7e2207623478fd23bdff0ce1db2d1025928522e7` |
| 71 | `docs/drafts/sequence_v1/ALPHA_ANSWER_BETA_SEQUENCE_20261129.md` | C6 | `SUB/20261129-164639-s16a_beta_sequence/docs/drafts/sequence_v1/ALPHA_ANSWER_BETA_SEQUENCE_20261129.md` | `2df72225bb752712af1a5d6f8e8c129e3a9a82a7a3fe7a1af667066e7e33bd81` |
| 72 | `docs/drafts/sequence_v1/MANIFEST.txt` | C rows | made by s99d: 2 lines (0 folder lines); full list `TW/s99d/_manifests_full/sequence_v1/MANIFEST_FULL.txt`, 2 lines, sha256 `54f0e0042272f585` | `78fa483b5785590428e3938719f816e1e41be08a8f4e4ed5e8bfa23970e6c8eb` |
| 73 | `docs/drafts/sequence_v1/TODO_BUILD_ORDER_SECTION_DRAFT.md` | C6 | `SUB/20261129-164639-s16a_beta_sequence/docs/drafts/sequence_v1/TODO_BUILD_ORDER_SECTION_DRAFT.md` | `d795719fe6ffd696f4148641c7da39daf633a4b8304b304d44df8ffe8676283c` |
| 74 | `docs/drafts/step06_v1/MANIFEST.txt` | C rows | made by s99d: 536 lines (9 folder lines); full list `TW/s99d/_manifests_full/step06_v1/MANIFEST_FULL.txt`, 352415 lines, sha256 `310e941b3f0aa936` | `d60817178a9394fb32f9d0112fd90d159c91db0d41a6a844fd7142a89121f878` |
| 75 | `docs/drafts/step06_v1/MAP_B17_AND_RAMDISK_20261202.md` | C7 | `SUB/20261202-072126-s42r_b17map/docs/drafts/step06_v1/MAP_B17_AND_RAMDISK_20261202.md` | `e7ad0e57e7b23791b484e0f69b2dc4d7a669713c75cf590e351c97a124daa003` |
| 76 | `docs/drafts/step06_v1/READY_STEP23_BATCH_V2_20261202.md` | C7 | `SUB/20261202-130449-s57f_step23fix/docs/drafts/step06_v1/READY_STEP23_BATCH_V2_20261202.md` | `5085f419b384200d39854ca453732f3c90bdf8bb8d3896b6a9cc588bbf5a2fe1` |
| 77 | `docs/drafts/step0_repair_v1/DESIGN_STEP0_REPAIR_20261128.md` | C3 | `SUB/20261128-104301-s5a_step0design/docs/drafts/step0_repair_v1/DESIGN_STEP0_REPAIR_20261128.md` | `bd34ee2539df1263831cbcf284ee82f16063e4a8ea0e7ce8cd1049d1b69bdc40` |
| 78 | `docs/drafts/step0_repair_v1/MANIFEST.txt` | C rows | made by s99d: 532 lines (1 folder lines); full list `TW/s99d/_manifests_full/step0_repair_v1/MANIFEST_FULL.txt`, 785 lines, sha256 `c2339a3516db90b2` | `dd6f003b861181c986766605e57a5f3c825d497dc02746530d7e4ddd36327325` |
| 79 | `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.from_s6e_step0sync.md` | C3 | `SUB/20261128-124331-s6e_step0sync/docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | `e72cbff1d2824481cde835b977ac5cb8b8e0381f6bdb17f23e259a2c4ffcd57e` |
| 80 | `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.from_s6g_step0fix2.md` | C3 | `SUB/20261128-134933-s6g_step0fix2/docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | `99751c443383bc3406fe8d1b811bf1238edcb714ca3f2bfb7560adc83b6145c2` |
| 81 | `docs/drafts/unit_w/MANIFEST.txt` | C rows | made by s99d: 65 lines (2 folder lines); full list `TW/s99d/_manifests_full/unit_w/MANIFEST_FULL.txt`, 65721 lines, sha256 `a315600d1dc368e7` | `1bd1484590bfd3a821f949004a1312d245d9846665257e2a43de70752b18bfc1` |
| 82 | `docs/drafts/unit_w/READY_W1_20261126.md` | C4 | `API/20261126-213336-build-w1/docs/drafts/unit_w/READY_W1_20261126.md` | `f596d0599bc89ba6cbe671db182d56685d305b369543ebe29ac5b696835a253f` |

Plus this report, `docs/drafts/item6_v1/READY_S99D_DOCS_LANDING_2_20261204.md` (its sha256 is printed by `owner_land.py`).

Manifests:

| Folder | MANIFEST.txt lines | folder lines | bytes | sha256 | full list lines | full list bytes | full list sha256 |
|---|---|---|---|---|---|---|---|
| `grading_v1` | 889 | 2 | 198,030 | `10a0c02ded528f0584fc93bf1d5011931687a4553b4e26f8e9634e9d5af8d334` | 2,990 | 721,183 | `beb836e03c902b9efd0d1bf0d97684cf197e6683d86a6398e5713d301359f78c` |
| `item4_v1` | 376 | 3 | 85,340 | `0d440dcc741118d9183949b8ea11f42052b536fb12bee79e3e38c57558723d7f` | 52,471 | 16,788,123 | `a4199828d6285ab07a564bd716403d20e6c9f584c175954311d2dfa2cde9e2d0` |
| `step0_repair_v1` | 532 | 1 | 130,027 | `dd6f003b861181c986766605e57a5f3c825d497dc02746530d7e4ddd36327325` | 785 | 180,680 | `c2339a3516db90b2cb1cfc8715bf87812a09cf52dbe54f7a5da9207162cc8011` |
| `unit_w` | 65 | 2 | 15,748 | `1bd1484590bfd3a821f949004a1312d245d9846665257e2a43de70752b18bfc1` | 65,721 | 16,938,319 | `a315600d1dc368e791c40834f014db0dc26ef07b23028a3bcedb0d3b436b8ab8` |
| `item6_v1` | 44 | 0 | 10,994 | `b6742fd0d3ab51a0eb0d80b1ddf293fa7f214c7dc69aa62a8d5dfcfd909a2944` | 44 | 8,714 | `6041d0829b7aefa029e67a17fa40870372d54b55cb84cd49f4ce2d894f641b01` |
| `loop_v1` | 2,258 | 31 | 484,171 | `1180c35a4e36f4e41e42c85b6e89e7021836e55a784541a6da8e193e2b5ce14d` | 59,770 | 13,871,160 | `aef95575dac7efbc3bf37ae031c462f026016872a09b1c47ec998bd368cd8676` |
| `sequence_v1` | 2 | 0 | 2,673 | `78fa483b5785590428e3938719f816e1e41be08a8f4e4ed5e8bfa23970e6c8eb` | 2 | 597 | `54f0e0042272f5857c83053f629d1093ef1a18f14bcf135978a683bcb51a22fe` |
| `item7_v1` | 415 | 2 | 99,719 | `c94c98d4e61909d8e97a092c16fe6223e4c84aeb8ec66e73d4c361299a228dfb` | 5,407 | 1,488,060 | `545b7d1ab85de578205fceb2415294a48483a687925b5c5271d05ec2666ee6b9` |
| `step06_v1` | 536 | 9 | 119,487 | `d60817178a9394fb32f9d0112fd90d159c91db0d41a6a844fd7142a89121f878` | 352,415 | 91,673,904 | `310e941b3f0aa93629c72f83f68d56ac2dcaf6bf5aa049e5b078e27d55d24d5f` |
| `hash_policy_v1` | 2,448 | 22 | 549,236 | `283d6308c608d5bd2afafc6153732b1ae139b42fe42d962fe35d69be9085982c` | 236,409 | 60,951,897 | `9e456461e18dd59fda383538eeceb2ec125e5f42cea848c12f81fa1c4c13a7a9` |
| `proof_20261202` | 6 | 0 | 4,053 | `9fa441d343017bae184599cbbdea861bb6ef456cbe8ef585e7f3b7cd7d019420` | 6 | 1,803 | `bfd3e94df25e0be5a412b2ac0b5915a4e0537d7c50bdd9b8001178276cd9383d` |
| `learning_loop_overview_v1` | 2 | 0 | 2,783 | `11f88c9f62a5ec4aa7804e21995e9adadf98782653b016511a6391b7bcb56993` | 2 | 646 | `c0ec578588c9ee345d851f9bdbac375fa1d9c65219ab3c2a740177599fa08e83` |
| `scratch_records_v1` | 14,231 | 64 | 2,956,927 | `36dace984ade9db8e4d9fe2134a122fcf34389c899fec342e05a5b096c745b13` | 160,488 | 37,266,176 | `1e822b92f189f3e3e3a5669631d1ac5626d3f756d3ebbbbf76057838978a3782` |

## 6. Guard run against the edited list

`_tools_s99d/run_c7.py` imports s98a's C7 check (`TW/s98a/scripts/todo_landing_check.py`, sha256 `1f29b9326b0f41e5`) read-only and
scans the three default roots against this folder's `docs/TODO_CONSOLIDATED.md`. Before the new rows: 207 of 310 named, 103 unnamed (`_tools_s99d/c7_run.txt`; s98a measured
233 at `56c5ee7`, its report line 226). After: **307 of 310 items named; 3 not** (`_tools_s99d/c7_run2.txt`): the loose files at the top of the three scan
roots (`API/` 171, `TW/` 3, `SUB/` 505 at the guard's count). Rows C26, C27, C28 name them, but the guard cannot name a root by
path (`folder_names` returns no spelling for the root itself, `todo_landing_check.py:516-532` in TW/s98a); only per-file sha256
prefixes would, and those files grow with every agent run. Proposed for the C15 build: let the root's own absolute path name
its loose files. Not changed here (s98a's code).

## 7. Things that went wrong, and other notes

- `RIG_DAY_OWNER_STEPS_20261126.md` was copied into `docs/drafts/scratch_records_v1/_staging/rig_ready/` by my first build (a citation
  match on an audit line that says it is not cited). I moved it to `_tools_s99d/not_landed/` (same bytes; the folder I had made for
  it was empty and removed) and rebuilt; it is not in the landing and its manifest line says `copy+state+src`.
- The first inventory run stopped at the 10-minute background limit, the second blocked on the named pipes. Both were mine and
  were stopped; the third run completed (the C9, C7 and C22 pass took 2 min 9 s, `_tools_s99d/inv2b_run.txt`).
- Not fixed, outside this task: `docs/LEADS.md:304`, `:381` still say L-4 and L-5 are "NOT YET COMMITTED" (`80d2bb4` landed both;
  recheck s98s1 section 4.2). One section 0 row (line 80 after this edit, "B-2 (attack s54x)") has three cells in a four-column
  table; it was so at `5fe26c7`.
- `TW/s99f` appeared while this task ran; it is named in C61 and was not read.
- No api-agent was launched; no agent cost.

## 8. UNVERIFIED

- Whether the 64,344 "unbacked" files have copies outside this inventory, and whether the `.git/objects` files in `s91`/`s92`
  clones hold anything this repository's objects do not.
- The state backup was checked at its HEAD tree only, by blob id; its older commits were not read.
- The audit's classes for C57-C59 ("landed in another form, superseded or test scratch") are the worktree audit's, reported by the
  guard run; not re-read folder by folder.
- Whether Phase A dashboard code was ever built (A24); whether `SUB/20261128-s6b_mutants` belongs to C3's task s6b (C36).
- Copied logs and manifests were not read for draw values; file names only were screened. No draw file was opened.
- Line counts and sizes in rows C25-C61 are from `find`/`du` during this task (`_tools_s99d/loose_measure.txt`); agent-record folders grow.

## 9. Owner questions (through the lead)

1. Manifests: keep the two-tier form (on main 4.7 MB; full per-file lists, 240 MB, off git in `TW/s99d/_manifests_full/`),
   or land the full lists too? If off git, where should the full lists live once `TW/s99d` is retired (the state backup reads TW)?
2. The 64,344 files in no backup (section 4): copy them to the C24 drive, or accept the source folders as their only home?
3. A24: is Phase B of the dashboard miner integration wanted?
4. C25: land the REV6 scraper draft and plan after a privacy read?

## 10. The landing command (Michael only)

83 paths, all new except `docs/TODO_CONSOLIDATED.md` (modify). From ser8:

```
ssh -t michael@192.168.3.177 'cd /home/michael/distributed_prng_analysis && python3 scripts/owner_land.py --worktree s99d \
  docs/drafts/dashboard_v1/CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md \
  docs/drafts/dashboard_v1/DESIGN_DASHBOARD_MINER_v1.md \
  docs/drafts/grading_v1/ATTACK2_GRADING_20261128.md \
  docs/drafts/grading_v1/ATTACK3_GRADING_20261129.md \
  docs/drafts/grading_v1/ATTACK_GRADING_20261128.md \
  docs/drafts/grading_v1/ATTACK_GRADING_FIX5_20261129.md \
  docs/drafts/grading_v1/ATTACK_GRADING_FIX6_20261130.md \
  docs/drafts/grading_v1/MANIFEST.txt \
  docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md \
  docs/drafts/hash_policy_v1/ATTACK_HASH_B1_B6_20261202.md \
  docs/drafts/hash_policy_v1/ATTACK_HASH_B7_B9_B10_B11_V2_20261202.md \
  docs/drafts/hash_policy_v1/ATTACK_HASH_FIXUPS_20261202.md \
  docs/drafts/hash_policy_v1/final71/PROOF_HASH_FINAL_71fc169_20261203.md \
  docs/drafts/hash_policy_v1/land71/PROOF_HASH_LAND_71fc169_20261202.md \
  docs/drafts/hash_policy_v1/MANIFEST.txt \
  docs/drafts/hash_policy_v1/r2attack/ATTACK_HASH_R2_FIX_20261202.md \
  docs/drafts/hash_policy_v1/r2fix/READY_HASH_R2_FIX_20261202.md \
  docs/drafts/hash_policy_v1/r3attack/ATTACK_HASH_R3_FIX_20261202.md \
  docs/drafts/hash_policy_v1/r3fix/READY_HASH_R3_FIX_20261202.md \
  docs/drafts/hash_policy_v1/r4attack/ATTACK_HASH_R4_FIX_20261202.md \
  docs/drafts/hash_policy_v1/r4fix/READY_HASH_R4_FIX_20261202.md \
  docs/drafts/hash_policy_v1/r5fix/READY_HASH_R5_FIX_20261203.md \
  docs/drafts/hash_policy_v1/READY_HASH_B1_B6_20261202.md \
  docs/drafts/hash_policy_v1/READY_HASH_B1_B6_V2_20261202.md \
  docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_20261202.md \
  docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_V2_20261202.md \
  docs/drafts/hash_policy_v1/READY_HASH_B7_B9_B10_B11_V3_20261202.md \
  docs/drafts/hash_policy_v1/READY_HASH_POLICY_COMBINED_20261202.md \
  docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md \
  docs/drafts/item4_v1/ATTACK_ITEM4_20261128.md \
  docs/drafts/item4_v1/ATTACK_ITEM4C_20261129.md \
  docs/drafts/item4_v1/ATTACK_ITEM4C_FIX1_20261130.md \
  docs/drafts/item4_v1/MANIFEST.txt \
  docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md \
  docs/drafts/item4_v1/READY_ITEM4C_20261129.md \
  docs/drafts/item4_v1/READY_ITEM4C_FIX1_20261129.md \
  docs/drafts/item4_v1/READY_ITEM4C_PORT_20261130.md \
  docs/drafts/item6_v1/ATTACK_ITEM6_V2_20261130.md \
  docs/drafts/item6_v1/ATTACK_ITEM6_V3_20261130.md \
  docs/drafts/item6_v1/ATTACK_ITEM6_V4_20261130.md \
  docs/drafts/item6_v1/ITEM6_PREP_20261130.md \
  docs/drafts/item6_v1/MANIFEST.txt \
  docs/drafts/item6_v1/READY_S99D_DOCS_LANDING_2_20261204.md \
  docs/drafts/item6_v1/RECHECK_SECTION3_ABC_20261204.md \
  docs/drafts/item6_v1/RECHECK_SECTION3_DEF_AND_4_20261204.md \
  docs/drafts/item6_v1/X-ITEM6-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md \
  docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.from_s83b_stalechunkf.md \
  docs/drafts/item7_v1/MANIFEST.txt \
  docs/drafts/item7_v1/PRIOR_RECORD_ITEM7_20261130.md \
  docs/drafts/item7_v1/READY_STEP3_STALE_CHUNK_FIX_20261203.from_s83b_stalechunkf.md \
  docs/drafts/learning_loop_overview_v1/MANIFEST.txt \
  docs/drafts/learning_loop_overview_v1/OVERVIEW_CLAIMS_AND_STRUCTURE_20261128.md \
  docs/drafts/learning_loop_overview_v1/RECONCILE_MAP_V1_2_20261128.md \
  docs/drafts/loop_v1/MANIFEST.txt \
  docs/drafts/loop_v1/PLAN_ITEM6_LOOP_WIRING_20261129.md \
  docs/drafts/loop_v1/PLAN_LAND_LL7_LL8_20261125.md \
  docs/drafts/loop_v1/SURVEY_CH14_LEARN_20261125.md \
  docs/drafts/loop_v1/SURVEY_ITEM5_BRANCHES_20261125.md \
  docs/drafts/loop_v1/X-LL6-BUNDLE_R2_ALPHA_CLOSING_NOTE.md \
  docs/drafts/loop_v1/X-LL6-BUNDLE_R2_ALPHA_REPLY.md \
  docs/drafts/loop_v1/X-LL-SWITCHES_R2_ALPHA_CLOSING_NOTE.md \
  docs/drafts/proof_20261202/ATTACK_LAST_FIXUPS_20261202.md \
  docs/drafts/proof_20261202/evidence_s60x/part2/PART2_FINDINGS.md \
  docs/drafts/proof_20261202/fixup_v1/ATTACK_FIXUP_R1_R2_20261202.md \
  docs/drafts/proof_20261202/fixup_v1/PROOF_FIXUP_RERUN_20261202.md \
  docs/drafts/proof_20261202/fixup_v1/READY_PROOF_FIXUP_R1_R2_20261202.md \
  docs/drafts/proof_20261202/MANIFEST.txt \
  docs/drafts/proof_20261202/PROOF_STEP23_AND_HASH_20261202.md \
  docs/drafts/scratch_records_v1/MANIFEST.txt \
  docs/drafts/scratch_records_v1/_staging/ll78/PLAN_LAND_LL7_LL8_20261126.md \
  docs/drafts/sequence_v1/ALPHA_ANSWER_BETA_SEQUENCE_20261129.md \
  docs/drafts/sequence_v1/MANIFEST.txt \
  docs/drafts/sequence_v1/TODO_BUILD_ORDER_SECTION_DRAFT.md \
  docs/drafts/step06_v1/MANIFEST.txt \
  docs/drafts/step06_v1/MAP_B17_AND_RAMDISK_20261202.md \
  docs/drafts/step06_v1/READY_STEP23_BATCH_V2_20261202.md \
  docs/drafts/step0_repair_v1/DESIGN_STEP0_REPAIR_20261128.md \
  docs/drafts/step0_repair_v1/MANIFEST.txt \
  docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.from_s6e_step0sync.md \
  docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.from_s6g_step0fix2.md \
  docs/drafts/unit_w/MANIFEST.txt \
  docs/drafts/unit_w/READY_W1_20261126.md \
  docs/TODO_CONSOLIDATED.md \
  -m "docs: section 0b C-row evidence as reports plus one MANIFEST per folder (owner 19:13); rows A24, C25-C61; S179 KPI row restored; 17 done rows to section 6, 2 to section 5; stale anchors; not-placed notes; dashboard Phase A design; section 3/4 rechecks (s99d)"'
```

Tools and intermediate data (not to land): `TW/s99d/_tools_s99d/` (`inventory.py`, `build_manifests.py`, `build_rows.py`,
`make_notes.py`, `edit_todo.py`, `hash_tree.py`, `run_c7.py`, `loose_measure.sh`, `inv2/`, `copy_hashes.tsv`, `manifest_stats.json`,
`c7_run2.txt`, and the unused first-run `inv/`), and `TW/s99d/_manifests_full/`.
