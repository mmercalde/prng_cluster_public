# AUDIT PASS 2, the rest reachable from VM101 (task s98p-c16-pass, 2026-12-04)

Row C16 of `docs/TODO_CONSOLIDATED.md` (`:204`), its parts that VM101 can reach read-only: (1) branches of both
GitHub remotes; (2) `~/piece_matcher_project`; (3) the content of the `data/` folders the audits list as not read;
(4) owner files in `logs/e2e_session/` (and `logs/skipsw_session/`) beyond what the audits named, checked against
the to-do rows. Owner, 2026-12-04 07:03: "I want to make 100% certain NOTHING gets ommitted like self play
previously.NOTHING!!!"

Clone: `/mnt/scratch/tfm_worktrees/s98p` (`~/tfm_worktrees` is a symlink to `/mnt/scratch/tfm_worktrees`), HEAD
`56c5ee7`, shared clone (alternates = the main checkout's object store). Read-only everywhere else. Written: this
file; refs `refs/audit98/{origin,public}/*` and fetched objects in this clone only; scratch in `/tmp/s98p_*`. Nothing
committed, pushed, deleted or launched; no GPU, no relay, no ssh to any host. No draw value was read into this
report. [Corrected by task s98p2-c16-pass-rest: the first session handed parts 2 and 3 to sub-agents and ended
before they reported; nothing of theirs is used. Parts 2, 3 and 4 below were done by the s98p2 session itself, no
sub-agent. Scratch in `/tmp/s98p2_*`; the working lists are in `audit_pass2_rest_work/` next to this file
(untracked, not proposed for landing, sha256 in section 3).]

Proposed row numbers (C25 onward, B39 onward) are provisional; another agent is editing the to-do file.

## Prior record

**Searches run** (all in this clone at `56c5ee7`):

```
F="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* \
   docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md"
for p in piece_matcher_project TODO-WHY-1 "undersized PSU|underpowered PSU|Zeus crashes is PSU" Kamrui Termux \
         "last 5 years|25 years" ls-remote "run4-prep/data|w3_binding_design"; do
  grep -l -i "$p" $F; grep -rl -i "$p" docs/exchange; done
grep -n "C16\|C1[7-9]\|C2[0-4]\|A2[2-3]\|B3[7-8]" docs/TODO_CONSOLIDATED.md
# per owner file: grep -c <file stem> docs/TODO_CONSOLIDATED.md; grep -rl <file stem> docs CLAUDE.md AGENTS.md
# per subject: grep -n -i on docs/TODO_CONSOLIDATED.md for evening, rank, k=100, OQ11, switch-on, rollback,
#   allowlist, bare-metal, v4.2, scraper, normaliz, packing, bench, why-report, Unit W, max_offset, macro
```

Results: `piece_matcher_project` in `CHAPTER_13_AUDIT.md`, `CHAPTER_13_LIVE_FEEDBACK_LOOP.md`, `TODO_CONSOLIDATED.md`
(A8 `:123`, C16 `:204`), 1 exchange file. `TODO-WHY-1` in `LEADS.md:891-892` only among the core files; 9 exchange
files. PSU, Kamrui, Termux: 0 hits in core files and exchange. "25 years": `PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md:278`
(a table of data sources, not the owner's question). `ls-remote`: 0. The large `data/` folder names: 0 in core files,
4 exchange files.

**Documents that already record the subject:**
- C16 itself and its afternoon note: `TODO_CONSOLIDATED.md:204`; the two pass-2 reports'
  "Not searched": `AUDIT_PASS2_FILES_20261204.md:451-470`, `AUDIT_PASS2_GIT_OBJECTS_20261204.md:141-145`, `:186-203`.
- Remotes: `AUDIT_PASS2_GIT_OBJECTS_20261204.md:141-145` ("Nothing unfetched" at 549b73a);
  `AUDIT_UNLANDED_BRANCHES_20261204.md:44-57` (per-branch verdicts); rows A7, A8, A11, C12, C13, C14.
- PIECE-MATCHER: row A8 (`:123`); section 4 UNKNOWN row (`:492`); `docs/drafts/masking_v1/PM_RECORD_INDEX_20261123.md:42`
  on branch `pm-record`.
- `data/`: rows C12, C13 (`:200-201`), C21 (`:209`), C23, C24 (`:212`); `AUDIT_PASS2_FILES_20261204.md` F5, F7, sections 3, 6.
- Owner files: `AUDIT_PASS2_FILES_20261204.md` section 4 (`:271-408`, all 127 `OWNER_*` files by name, 15 marked NOT CITED).

**Labels:** one per finding, in each part below and in the summary table at the end.

**Not searched:** ser8 and its archives; the Zeus Proxmox host (including backup copy 1 and `/mnt/crucial-bk/dump`);
the three rigs and their CTs; `.127`; the private backup repository's content (`backup` remote,
`tfm-state-private`); project documents outside the repository (the claude.ai project, including
`TFM_SESSION_HANDOFF_20261202.md`, which two owner files cite and which is not on this box: `find /home/michael
/mnt/scratch -name 'TFM_SESSION_HANDOFF_20261202*'` returned nothing); `~/claude-api-agents`; the 56 key-pattern paths.

## 1. Branches of both remotes

Commands (in this clone only):

```
git ls-remote git@github.com:mmercalde/prng_cluster_project.git   # 23 lines: HEAD, 16 branches, 6 tag lines
git ls-remote git@github.com:mmercalde/prng_cluster_public.git    # 12 lines: HEAD, 5 branches, 6 tag lines
git fetch --no-tags <origin url> '+refs/heads/*:refs/audit98/origin/*'
git fetch --no-tags <public url> '+refs/heads/*:refs/audit98/public/*'
diff <(main checkout's refs/remotes/*) <(this clone's refs/audit98/*)  -> IDENTICAL (21 refs)
```

Both HEADs are `56c5ee7` = main. Every branch on both remotes is at the same commit as the main checkout's
remote-tracking ref, so **no branch is unfetched** (ALREADY RECORDED as of `549b73a`:
`AUDIT_PASS2_GIT_OBJECTS_20261204.md:143-145`; it counted 15 origin branches, `ls-remote` now shows 16 including
`main`; the branch set is the one the first audit read). Tags are the same six on both remotes.

Each branch against main (`git rev-list --left-right --count main...<ref>`, `git diff --name-only main...<ref>`):

| Remote branch | Behind / ahead of main | Tip date | Files changed on the branch | First audit verdict | Row |
|---|---|---|---|---|---|
| origin/anchor-brief2 | 92 / 3 | 2026-11-24 | 24 | Code ON MAIN; open items in docs (`AUDIT_UNLANDED_BRANCHES:44`) | C13 (its `data/`) |
| origin/ch14-diag | 92 / 1 | 2026-11-23 | 16 | Code ON MAIN (`:45`, section 10) | none needed (ON MAIN) |
| origin/ch14-learn | 92 / 2 | 2026-11-24 | 17 | notes NOT ON MAIN | A7, C12, C13, C14 |
| origin/e2e-grader | 92 / 2 | 2026-11-24 | 24 | ON MAIN (`:47`) | C13 (its `data/`) |
| origin/e2e-map | 92 / 2 | 2026-11-24 | 25 | ON MAIN; 2 uncommitted surveys (`:48`) | C12 |
| origin/e2e-vote | 92 / 2 | 2026-11-24 | 10 | ON MAIN (`:49`) | C13 (its `data/`) |
| origin/pm-record | 92 / 1 | 2026-11-23 | 1 | held off main | A8, C14 |
| origin/practice-streams | 92 / 1 | 2026-11-23 | 4 | cited as `branch:` path | C14 |
| origin/pwc-offset | 98 / 1 | 2026-11-23 | 69 | | C14 |
| origin/s129b-a-chunk-fix (= public) | 673 / 0 | 2026-03-08 | 0 | fully contained in main | none needed |
| origin/s167-clean (= public) | 421 / 0 | 2026-04-24 | 0 | fully contained in main | none needed |
| origin/s172-bp-r3-review (= public) | 226 / 1 | 2026-08-07 | 4 | ON MAIN as `27ae7a9` (`:53`) | none needed |
| origin/s173_pre_split_backup | 419 / 1 | 2026-05-03 | 57 | | C14 |
| origin/selfplay-nn | 92 / 1 | 2026-11-23 | 15 | | C14, item 6 row |
| origin/step2-repair | 92 / 2 | 2026-11-24 | 48 | | C12, C14 |
| public/claude/project-status-review-r222oc | 399 / 2 | 2026-07-13 | 1 | doc NOT ON MAIN (`:57`) | A11 |

"Behind 92" is counted from today's `56c5ee7`; the first audit compared at `41ad509`. No branch moved since: every
tip date is before the first audit, and every ref equals the main checkout's tracking ref. **Result: ALREADY RECORDED;
no new row.**

## Prior record for parts 2-4 (added by s98p2)

Searches run, besides those above (to-do file read at main `5fe26c7` as `git show 5fe26c7:docs/TODO_CONSOLIDATED.md`,
680 lines; every to-do line number in parts 2-4 is at `5fe26c7`, where row A8 is `:124` and C13 is `:207`):

```
git grep -l -i -F <term> 5fe26c7 -- docs CLAUDE.md AGENTS.md   # for: 1992-04-13, draw-method, undersized PSU,
  # underpowered PSU, Zeus crashes, 2010-08-24, 2019-04-29, LAMBDA_SIZE, v4.2 formula, Kamrui, Vultr, pre-November,
  # enough data to extract, VM100, test itself creates, last 5 years, alpha one, six blocks, .md and .sh,
  # piece_matcher_state, PIECE_MATCHER_CLAUDE_CODE_INSTRUCTION, full-search pool, premature, option C, release rule,
  # backfill, and every owner file name (130 files)
grep -n -i -F <term> /tmp/s98p2_todo.md   # 150 subject terms (list in the command history; results quoted below)
```

Documents found that already record the subjects: A8 `:124` (PIECE-MATCHER); C13 `:207`, C18 `:212`, C24 `:218`
(data, backup); item 7 row `:76` (all twelve item 7 answers, the gate's release rule, OQ-2/4/5, the per-request
limit); B7 `:151` (count evening draws); `:96` (rank as a screen objective); `:94` (item 5); scraper rows `:354-355`;
`docs/drafts/item7_v1/PLAN_ITEM7_v1_20261130.md:256`, `:319`, `:564` (1992-2000 backfill, R16);
`docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:45` (release option C);
`docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md:151` (anomaly-date windows);
`docs/drafts/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md:71` (v4.2 note); `AUDIT_PASS2_FILES_20261204.md` F7, section 4,
"Not searched" `:460-469`; `AUDIT_UNLANDED_WORKTREES_20261204.md:45-46` (method).

Not searched, besides the list above: the content of any draw file (`daily3.csv`, `multigame.csv`, the PM `html`
pages, `.npz`); the Zeus host copy `root@192.168.3.128:/mnt/crucial-bk/tfm-only-copy-20261204/` (only the VM101
copy `~/tfm_only_copy_20261204/` was compared); owner words that exist only in chat or in project documents.

## 2. `~/piece_matcher_project`

**What it is** (commands: `du -sh`, `du -sb`, `find -type f | wc -l`, `ls`, extension counts; no draw file opened):

| Part | Files | Size | What |
|---|---|---|---|
| top level | 11 | 0.1 MB | seven phase briefs `PIECE_MATCHER_PHASE_0_5` .. `_7_SEGMENT_MOSAIC.md`, `evidence.py`, `__init__.py`, `.gitignore`, `SESSION_CHANGELOG_20260819_S1.md` |
| `harness/` | 99 | 1.3 MB | the phase scripts `p2_*` .. `p7_*`, `t1_*` .. `t3_*`, `plant.py`, `parity.py` |
| `docs/` | 12 | 1.1 MB | phase reports P0-P7, PM `LEADS.md`, `DAILY_SLP_06-2021_for_RFP.pdf` |
| `bench/`, `search/`, `kernels/`, `mapping/`, `extract/`, `reference/` | 41 | 0.5 MB | benchmarks and costing, search code, kernels |
| `.vendor/` | 137 | 252 MB | third-party libraries (fpylll, z3, cysignals) |
| `data/` | 886 | 6.1 GB | `t1_rerun/` 6.1 GB (315 `.npz` per-seed arrays, 315 `.jsonl`, chains, costing); `p7/` 21 MB, `p5_piecematch/` 5.2 MB, `p4/` 2.2 MB, `p55/`, `p6/`; `daily3.csv` 1.2 MB and `multigame.csv` 1.6 MB (draw histories, not opened); fetch scripts |
| total | **1,188** | **6,803,881,016 B** (6.4 GiB) | every file dated 2026-08 (`find -printf '%TY-%Tm'`) |

**Git state:** not a repository at any level (`git status` in the folder: `fatal: not a git repository`). It holds a
`.gitignore` (`__pycache__/`, `*.pyc`), so a repository was intended and never made.

**Second copy, by content** (this closes the "no file hashed" gap of `AUDIT_PASS2_FILES_20261204.md:460-463`): sha256
of all 1,188 files (`PM_PROJECT_SHA256.txt.gz`); `find / -xdev` and `find /mnt/scratch -xdev` listed every file on the
box, the 336,831 files outside the folder whose size equals a PM file's size were hashed and compared; the repository's
object store (`git cat-file --batch-all-objects`, 10,075 blobs) was compared by blob id; `~/tfm_only_copy_20261204/`
(462,324 files) and `~/tfm_state_backup/` (22,136 files) were hashed whole. Result:

- 50 files are inside `~/Downloads/piece_matcher_docs.tar.gz` (248,771 B, sha256 `6b4310d0`; the phase briefs and the
  `data/p7` write-ups), same disk. (Their other matches are `/tmp/s98p_pm/tar/`, the first session's unpacking in `/tmp`.)
- 1 file, `docs/DAILY_SLP_06-2021_for_RFP.pdf`, is byte-identical to main's
  `docs/reference/CA_DAILY_SLP_DRAW_PROCEDURES_20210609.pdf` (blob `e1c41b47`).
- 7 are generic (vendor `INSTALLER`/`WHEEL`/`LICENSE`, empty files, one `.pid`).
- **1,130 files, 6,802,259,679 B, have no other copy on VM101**: all of `harness/`, `search/`, `kernels/`,
  `mapping/`, `extract/`, `bench/`, 642 files (6.5 GB) of `data/t1_rerun`, 108 of `data/p7`, the two draw files.
  0 are in the state backup; 3 hashes (vendor `INSTALLER` files) are in the only-copy folder.

**Related, not named by any row:**
- `~/piece_matcher_state/`: 146,712,322 B, 1,590 files (1,553 `.html` pages saved from draw-history sites, in
  `p2_raw/{calotteryx,daily3,lotteryusa}` and `p3_raw/{daily4,dailyderby,fantasy5}`; 36 `.json`; `p1_coverage.sqlite3`),
  dated 2026-08-18/19, not in git, 0 of its 1,590 hashes in the only-copy folder or the state backup. Named on main only
  by `AUDIT_PASS2_FILES_20261204.md:462` ("Related"). **NEW** (extends A8).
- `~/PIECE_MATCHER_CLAUDE_CODE_INSTRUCTION_v1_2.md` (13,201 B, sha256 `7f328862`): no other copy (not in the only-copy
  folder, the state backup or main; the only file of that name under `/`). Named on main only by the same audit line.

**Named by main or a row:** A8 (`:124`) names `~/piece_matcher_project` ("not in git, no second copy, 6.1 GB `data/`
without backup"); `docs/CHAPTER_13_AUDIT.md:383`, `:390`, `:399` and `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:1808`
name it as deliberately not searched; `:498` of the to-do file (the UNKNOWN row for `SESSION_CHANGELOG_20260819_S1.md`).
Owner words on PIECE-MATCHER: `OWNER_INTENT_piece_matcher_mask_ml_20261123.txt:2`, `OWNER_DIRECTION_mask_plan_and_switches_20261123.txt:2`
("Originally the piece matcher was a separate code from TFM"), `OWNER_GO_piece_matcher_practice_streams_20261123.txt:4`.

**Labels:** the folder and its having no backup: ALREADY RECORDED (A8). Measured now and not in A8: the gap is the
whole folder, code included (1,130 files, 6.80 GB), not only `data/`; and the 50-file tarball in `~/Downloads` is a
partial copy on the same disk. `~/piece_matcher_state` and the instruction file: NEW (row P-1 below). A8 is HELD by
the owner pending his project-separation question, so no row proposes moving anything into TFM; the proposal is a
backup only.

## 3. The `data/` folders the audits list as not read

**Method.** The first audit hashed worktree changes "leaving out `__pycache__`, `logs/` and `data/`"
(`AUDIT_UNLANDED_WORKTREES_20261204.md:45-46`). Pass 2 kept, for each worktree, "every ignored file outside `docs/`
and `tests/`" (`AUDIT_PASS2_FILES_20261204.md:74-75`). So an **untracked file under a worktree's `data/` that git does
not ignore was in neither audit.** This pass:

1. Surveyed the five C13 folders, the folders the pass-2 report names (F7: `run4-prep`, `w3_binding_design`,
   `API/...-fix-ll8-beta-r1`, `API/...-build-ll7-ll8-087bc36`, `ch14diag-land2`, `SUB/...-s11k_gradefix5`; `e2e-map`)
   and every other worktree `data/` of 50 MB or more (46 folders, `DATA_FOLDERS_SURVEYED.txt`), with `cover.py`: per
   file sha256 and git blob id; "on main" = blob in main's history (`git rev-list --objects main`, 6,139 blobs); "in the
   state backup" = sha256 in `~/tfm_state_backup`; "in the copy" = sha256 anywhere in `~/tfm_only_copy_20261204/`.
2. Then swept **every** worktree (`TW/*`, `SUB/*`, `API/*`, `s91/*`, `s92/*`) with
   `git ls-files --others --exclude-standard -- data` (untracked, not ignored): 1,720,394 entries, of which 1,377 are
   nested test repositories (the pass-2 F9 set, covered there); 1,619,983 files hashed.
3. Checked the untracked `logs/` the same way: 0 untracked, not-ignored files under any worktree `logs/` (all are
   ignored, so pass 2 had them).

**Finding (NEW, row D-1 below).** Files under worktree `data/` folders that are not on main, not in the state backup,
and whose content is nowhere in `~/tfm_only_copy_20261204/`:

| | Files | Bytes | Distinct contents | Distinct bytes |
|---|---|---|---|---|
| untracked, not ignored (missed by both audits) | 60,375 | 5,859,349,864 | 38,897 | 976,161,099 |
| ignored (pass 2 saw them; the copy still lacks them) | 2,209 | 30,301,853 | 2,027 | — |
| **total** | **62,584** | **5.89 GB** | **40,924** | **1.01 GB** |

All dated 2026-11-14 to 2026-12-01 (`stat`), so none is newer than the audits. 59,198 are outside any nested
repository. Kinds: 22,512 `.jsonl`, 9,025 `.txt`, 6,129 `.py` (lane code copies), 4,497 `.stdout`, 3,834 `.npz`,
2,843 `.watch`, 2,766 `.stderr`. 95 worktrees hold some (`DATA_GAP_BY_WORKTREE.tsv`); the largest:

| Worktree | Files | MB | Distinct | Cited on main (`git grep -l <name>/data 5fe26c7`) |
|---|---|---|---|---|
| TW/step1_search | 2,242 | 3,134.7 | 178 (101.6 MB) | 3; `owner_land/test_*` 1,490 files, `step1_search_runs/{r2_full,r3_full,after_full,baseline2}` 589 |
| TW/e2e-grader | 6,292 | 554.7 | 2,238 | 5 (C13) |
| TW/selfplay-nn | 3,784 | 399.9 | 1,583 | 2 |
| TW/w3_binding_design | 6,193 | 289.0 | 4,686 | 1 |
| TW/e2e-map | 6,571 | 222.9 | 5,181 | 23 (C12) |
| API/20261126-213336-build-w1 | 1,145 | 209.3 | 767 | 0 |
| TW/e2e-vote | 570 | 162.8 | 502 | 11 (C13) |
| TW/w2_watcher_hook | 3,104 | 162.7 | 2,418 | 0 |
| TW/registry-repair | 1,577 | 110.3 | 749 | 1 |
| API/20261126-171331-fix2-ll8-anorm | 2,546 | 101.5 | 279 | 5 (by worktree name) |
| API/20261126-153649-fix-ll8-beta-r1 | 2,308 | 95.1 | 203 | 6 (by worktree name) |
| TW/ch14-learn | 94 | 78.3 | 76 | 3 (C13) |
| 83 more worktrees | 25,858 | 286.7 | | `DATA_GAP_BY_WORKTREE.tsv` |

**The C13 folders and the named ones** (survey of step 1; "gap" = files / MB not on main, not in the state backup,
content not in the copy):

| Folder | Files | MB | Main kinds | On main | Gap | Cited on main (files) |
|---|---|---|---|---|---|---|
| TW/anchor-brief2/data (C13) | 212 | 3.9 | .log 80 .txt 52 .pid 19 .out 18 | 21 | 20 / 0.3 (12 `.time`, 4 `.txt`, 2 `.pid`, `.py`, `.diff`) | 4 |
| TW/ch14-learn/data/ch14_learn (C13) | 1,247 | 2,814.4 | .json 571 .log 204 .txt 123 .db 106 .npy 97 | 45 | 94 / 78.3 (37 `.txt`, 19 `.npz`, 15 `.py`, 10 `.jsonl`) | 3 |
| TW/e2e-grader/data (C13) | 33,731 | 664.9 | .json 13,152 .py 9,436 .jsonl 3,112 | 4 | 6,292 / 554.7 (of the 5,644 untracked: 3,112 `.jsonl`, 1,235 no extension, 623 `.txt`, 604 `.py`) | 5 |
| TW/e2e-vote/data (C13) | 2,128 | 347.2 | .json 1,125 .jsonl 819 .log 37 .pth 33 | 3 | 570 / 162.8 (509 `.jsonl`) | 11 |
| TW/pwc-offset/logs/parked_capture (C13) | 8 | 0.4 | .py 4 .patch .md .txt SHA256SUMS | 0 | 0 (all 8 in the copy and in the state backup) | 3 |
| TW/run4-prep/data (F7) | 496 | 1,657.1 | .log 495 | 84 | 0 | 2 |
| TW/w3_binding_design/data (F7) | 79,644 | 5,655.5 | .json .py .jsonl .md | 21,997 | 6,193 / 289.0 | 1 |
| TW/e2e-map/data (C12) | 16,380 | 1,718.7 | .json .txt .log .jsonl | 454 | 6,571 / 222.9 | 23 |
| TW/ch14diag-land2/data (F7) | 9,307 | 426.3 | .json .py .txt .log | 2,218 | 537 / 19.7 | 4 |
| API/...-fix-ll8-beta-r1/data (F7) | 12,624 | 828.7 | .json .npz .jsonl | 566 | 2,308 / 95.1 | 1 |
| API/...-build-ll7-ll8-087bc36/data (F7) | 349 | 298.1 | .json 260 .log 67 | 1 | 16 / 0.3 | 1 |
| SUB/...-s11k_gradefix5/data (F7) | 14,918 | 361.9 | .json .jsonl .log .npz | 1,451 | 1,963 / 25.8 | 1 |

File counts exclude nested `.git` folders, so they are below `find | wc -l` for `e2e-grader` (49,893) and
`w3_binding_design` (80,091). The rest of the 46 folders: `DATA_FOLDER_COVER.jsonl`.

**What this means, as facts:** C13's folders are mostly in the copy, but not wholly: `ch14-learn` 94 files (78 MB),
`e2e-grader` 6,292 (555 MB), `e2e-vote` 570 (163 MB) and `anchor-brief2` 20 are on this box only. `pwc-offset`'s
parked capture is fully held. The C24 note "COPIED, 16.93 GB, 462,324 files" (`:218`) is the count of the pass-2 set;
it does not include the 62,584 files above, because pass 2 never listed the untracked ones. The owner ruled on
2026-12-02 that the **state backup** keeps only `.md` and `.sh` from worktree untracked `data/`
(`OWNER_RULING_state_backup_rules_20261202.txt:3`); that ruling is about the 2-hourly backup, not about the one-time
copy he approved on 2026-12-04 12:37 ("4.yes.if it's safe", `OWNER_RULING_s90_landing_20261204.txt:44-45`). Whether
these files are worth keeping is the owner's call; how much is test scaffolding and how much is run evidence was not
measured file by file (the cited-on-main column is the only relevance measure taken).

**Work files** (`docs/drafts/item6_v1/audit_pass2_rest_work/`, untracked, not proposed for landing; no draw value in
any of them, paths and hashes only):

```
1108faa3622d0e54a6d0be88f3368e681af31efb064144e8bb2c03949f42d650  DATA_GAP_FILES.tsv.gz        (62,584 rows: sha256, bytes, path)
d625f311edb3e7eca3ba5f9c893530d7fb0c6feb2caa5828c56bd7005d8eaa0a  DATA_GAP_BY_WORKTREE.tsv     (95 worktrees)
a55d60f3fb305a8c807d7db66883a44ba7fd91f9e142bc585b2927bf67790623  DATA_FOLDER_COVER.jsonl      (46 folders)
0d26830c97c6f70e6f03119553409691579b7867df3c5419ebbd3407731ed843  DATA_FOLDERS_SURVEYED.txt
a2b75eac77294954e2487cd48223da0e2c543bc6f76e7c9098a4b976435c74c2  PM_PROJECT_SHA256.txt.gz     (1,188 PM files)
f4f22c1ae78795ee6ced0549ca2c25b1a0b55cde1537562f17a4c46838e1e8fd  OWNER_FILES_CITATIONS.tsv    (130 owner files)
2851becc28d0b74770bf5b80fd3e0d7d119f08bf2666c48fbe1e25d311f8fca1  cover.py
```

## 4. Owner files in `logs/e2e_session/` and `logs/skipsw_session/`

Read-only in `/home/michael/distributed_prng_analysis/logs/`. Read in full: all 127 `OWNER_*` files (119 + 8) and the
three lead notes that carry owner words (`GO_ONE_CARD_TIMING_20261124.txt`, `NOTE_zeus_crash_cause_psu_20261124.txt`,
`NOTE_zeus_reboot_20261123.txt`). The 101 `TASK_*`, `LEAD_*`, relay and receipt files are agent briefs and logs and
were listed, not read. `e2e_session/private_20261204/` holds two lead documents (the pass-2 report and the hosts map),
not owner words. For each file: its name hits in the to-do file at `5fe26c7` and in main's tree
(`OWNER_FILES_CITATIONS.tsv`); then each approval, ruling, direction or open question in it was checked against the
rows by subject (searches in the Prior record above).

**Result.** 47 of the 130 files are named by a to-do row; 82 more are named elsewhere on main (for 15 of them the only
file is the pass-2 table); 1 (`NOTE_zeus_crash_cause_psu_20261124.txt`) is named nowhere. By content:

- **Done, nothing open** (a go, a landing yes, or a ruling whose work has landed): all `OWNER_GO_*` (16), the
  `OWNER_YES_*` (3), `OWNER_OVERRIDE_*` (3), the landing and Beta-round rulings (`beta_rounds_*`, `beta_send_if_green`,
  `brief2_goes_ahead`, `ch14diag_R2`, `docs_commit_evening`, `docs_sync`, `fixture_commits`, `gemini_role`,
  `grading_land_auth`, `grading_link`, `guard_beta_code_round`, `hash_chain_and_headpin_land`, `item3_*`, `item4_*`,
  `item6_*`, `land_auth_*`, `land_step23_and_hash_fixpass`, `ll6_land_after_test_fixes`, `record_training_input_on`,
  `step0_build`, `step5_go_ch14_beta_holds`, `switch_registration_order`, `todo_*`, `W2_step6_survivor_source`,
  `watcher_applied_record`, `outcome_log_before_item6`, `observation_console`, `scratch_cleanup`,
  `selfplay_contract_not_binding`, `architecture_reference`, `defaults`, `benching_switch`, `ll78_plan`,
  `step23_*`, `o6_automatic`, `rig6600_amdgpu_loadfile`, `backup_push_and_rigs_on`, `phone_outside_ports`,
  `OWNER_DELEGATION_retire_test_prediction_generator`, `OWNER_DIRECTION_reboot_then_lane1`, skipsw `baseline_3030`,
  `step2_O1`, `step2_O2`, `OWNER_DIRECTION_e2e`). Where one of these leaves a later step, the row exists: TODO-WHY-1
  (`OWNER_RULINGS_pending_list_20261124.txt:27-28`, "Ok. Don't forget") is the Unit W row `:56` ("Queue half waits for
  real why-reports"); the shared ramdisk (`OWNER_RULING_b17_ramdisk_same_batch_20261202.txt:13`) is `:78`; 4c
  option 2 is `:61`; the hash items are the B8 rows; the Console and cleanup rule are `:107`; the frontier review is
  `:105`; the old addresses are A14 `:130` (including the Vultr draft of `OWNER_RULING_ser8_addr_fixes_20261201.txt:1`,
  which belongs to the hosts map) and `OWNER_RULING_remove_baremetal_profile_20261201.txt`.
- **Item 7 (all twelve answers, finish line, plans v2/v3, d1, d2, the not-ruled points of
  `OWNER_RECORD_evening_20261201.txt:3`, `:7`):** ALREADY RECORDED in the item 7 row `:76`, including the per-request
  limit ("proposed, not ruled"), WATCHER changing the gate's settings (NOT RULED), the gate's release rule, OQ-2/4/5,
  and the automatic rollback and stop intentions ("To-do lines owed at the item 7 landing"). The side item of
  `OWNER_RULING_item7_q10_retrain_policy_20261201.txt:3` (audit of pre-November result folders) was done:
  `docs/drafts/item7_v1/AUDIT_INSPECTED_RANGES_OLD_RUNS_20261201.md:1`.
- **Selfplay and screen** (`OWNER_RECORD_selfplay_evening_20261203.txt`, `OWNER_RULING_s90_landing_20261204.txt`,
  `OWNER_GO_cheap_screen_20261123.txt`, `OWNER_RULINGS_pending_list_20261124.txt` #3, #4a, #4b, #5):
  ALREADY RECORDED: `:95` (practice streams, "Q2-Q5 not asked"), `:96` (screen; rank objective not ruled), `:101`
  (discovery boundary), B41 `:185` (RANGE-MINER as the selfplay engine, when selfplay runs, "the operating contract is
  tentative"), C18 `:212` and C24 `:218` (the 12:37 backup answers), A1 (item 7 Lane 1). The 12:37 answer "2.i don't
  know" (naming non-TFM folders) is handled in `AUDIT_PASS2_FILES_20261204.md:3`.
- **Data and learning directions of 2026-11-23** (`any_window`, `autonomy_switches`, `learning_loop_team`,
  `ml_adjusts_window`, `ml_device`, `selfplay_nn`, `nn_card_packing`, `mask_plan_and_switches`,
  `OWNER_INTENT_piece_matcher_mask_ml`, `OWNER_GO_macro_one_card_timing` takeaways): ALREADY RECORDED in rows
  `:359` (Step 0 switches, "found: owner 2026-11-23 (any window)"), `:94` (item 5), `:342` (NN in selfplay with
  y-normalisation), `:344` (NN card packing), B27 `:171` (macro view), `:95`/B16 `:160` and
  `DESIGN_PRACTICE_STREAMS_20261123.md:151` (the anomaly-date windows, midday 2019-04-29..05-03 and evening
  2010-08-24..28), A8 `:124`.
- **`OWNER_DIRECTION_full_history_rank_evening_20261123.txt`** (not cited anywhere on main except the pass-2 table):
  "Score every draw by rank" is `:96` and `:345`; "Count evening draws too" is B7 `:151` (Q6, "OPEN, not asked").
  Its first line has no row (N-2 below).

**NEW findings (no row at `5fe26c7`), word for word:**

N-1. Zeus crash cause and the card-run rule.
`logs/e2e_session/NOTE_zeus_crash_cause_psu_20261124.txt:2`: "Let's document that the Zeus crashes is PSU. I have an
undersized PSU that's why"; `logs/e2e_session/OWNER_CORRECTION_core_limit_PSU_20261127.txt:2`: "this needs to be
removed as the reason for the reboot was an underpowered PSU", with the lead's line `:3` "Card jobs while he games on
VM100 still need his word first (his rule: tell him before any card run)". The NOTE file is named by no file on main;
`git grep` of "undersized PSU", "underpowered PSU", "Zeus crashes" at `5fe26c7` gives 0 hits; the to-do file's two
PSU hits (`:131`, `:307`) are about the rigs. The NOTE's line `:5` (PSU before any processor upgrade) is the lead's
inference, not the owner's words.

N-2. How much history the learners use.
`logs/e2e_session/OWNER_DIRECTION_full_history_rank_evening_20261123.txt:2`: "WHY are we only using the last 5 years?
you cant list reasons the model isnt learning and show me that we are only using 5 of the last 25 years."
`logs/e2e_session/OWNER_RULING_e2e_Q1_20261123.txt:3`: "My only question is about the length of the draws. Is it
enough data to extract?" `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:5`: "make ure we get a complete public
history-i think the ca lottery page only serves recent public draws"; `:6`: "lets obtain the history as far back as we
can(without going bankrupt) tfm is a learning algo so regardless it will function"; `:14`: "I thought the whole point
of the database was to have all the draws to lean from."; `:15`: "Adding a tag with balls or draws is adding
unnecessary work", read by the lead at `:16` as "all draws from 1992-04-13 onward go into the dataset when the scraper
is built. No draw-method tag and no source-count tag." Recorded on main only inside plans: the 1992-2000 backfill is
R16 in `docs/drafts/item7_v1/PLAN_ITEM7_v1_20261130.md:256`, `:319`, `:564` ("whether it will hold 1992-1999 rows
(R16): UNVERIFIED"). The scraper rows `:354-355` do not carry it, and no row answers the two questions. Partly
answered in substance by the gate slices (2006-2021, `:76`) and the discovery prefix (2000-2007, `:101`); whether
Steps 3-5 and the walk-forward now train on more than 2021-2026 was not checked.

N-3. Step 2 v4.2 terms, the question left for later.
`logs/skipsw_session/OWNER_NOTE_step2_v42_terms_20261122.txt:2`: "Since during those early sessions I.e s107 and s108
the code was only looking at slivers of the seed space and those resulting decisions to remove those data points (
which seem like ml ) were probably premature"; the lead's line `:3`: "open question recorded for when a full-search
pool exists". Main records the keep-the-locals part (`BRIEF_STAGE1_STAGE2.md:71`, `READY_C2.md:65`). No row holds
the open question (to-do file: 0 hits for v4.2, LAMBDA, S107, S108; B4 `:148` is the related `max_offset` row).

N-4. State backup rules of 2026-12-02.
`logs/e2e_session/OWNER_RULING_state_backup_rules_20261202.txt:1`: "#1 yes-keep #2 -yes keep that rule." (`:2` "#1 =
keep .claude/settings.local.json in the state backup"; `:3` "#2 = keep the s40 rule: worktree untracked data/ saves
only .md and .sh"); `:6` "yes to go ahead"; `:7` "yes to 1 and 2" (dataset files and `.s172_accumulator/` added to the
selection rule; push of `~/claude-api-agents` 9d00c9d). Named on main only by the pass-2 table; C18 `:212` describes
the backup without these rules. Bearing: the `.md`/`.sh` rule is why the 62,584 files of section 3 are in no backup.

N-5. Kamrui key.
`logs/e2e_session/OWNER_DIRECTION_kamrui_key_20261202.txt:2`: "can we fix this"; `:3`: "Not a plain yes. Alpha
acted on it: the phone's public key was added to Kamrui ~/.ssh/authorized_keys (backup authorized_keys.bak_20261202).
Reversible. Flagged as a slip in the handoff section 8." Infrastructure, not TFM code; named on main only by the
pass-2 table; no row asks the owner to keep or reverse it. The handoff it cites (`TFM_SESSION_HANDOFF_20261202.md`)
is not on this box.

N-6 and N-7 are this report's measurements (sections 2 and 3), not owner words.

## NEW rows proposed

Numbers are placeholders; another agent is editing the to-do file. Each row text is ready to paste.

| Id | Finding | Proposed row text |
|---|---|---|
| P-1 | Section 2 | `\| C?? / not placed (PIECE-MATCHER, backup) \| PIECE-MATCHER material with no second copy on VM101, measured 2026-12-04 by sha256 against the whole box, the repository objects, ~/tfm_only_copy_20261204 and the state backup: ~/piece_matcher_project 1,130 of 1,188 files, 6.80 GB (code and data; 50 docs also in ~/Downloads/piece_matcher_docs.tar.gz on the same disk); ~/piece_matcher_state 1,590 files, 147 MB (saved draw-history pages, coverage DB); ~/PIECE_MATCHER_CLAUDE_CODE_INSTRUCTION_v1_2.md (7f328862). None in git, none in either backup \| NO BACKUP. Next: owner: back up as a separate project (A8 stays HELD; nothing moves into TFM) \| docs/drafts/item6_v1/AUDIT_PASS2_REST_20261204.md section 2 \|` |
| P-2 (D-1) | Section 3 | `\| C?? / not placed (backup) \| Untracked, not-ignored files in worktree data/ folders were in neither audit (first audit left out data/; pass 2 took ignored files only): 60,375 such files (5.86 GB; 38,897 distinct, 0.98 GB) plus 2,209 ignored ones (30 MB) are not on main, not in the state backup and not in ~/tfm_only_copy_20261204, in 95 worktrees; largest step1_search 3.13 GB (178 distinct), e2e-grader 555 MB, selfplay-nn 400 MB, w3_binding_design 289 MB, e2e-map 223 MB, build-w1 209 MB, e2e-vote 163 MB; C13 folders: ch14-learn 94 files 78 MB, e2e-grader 6,292, e2e-vote 570, anchor-brief2 20 still on this box only. The state backup leaves them out by the owner's s40 rule (2026-12-02) \| NOT BACKED UP. Next: owner: copy them (deduplicated, about 1 GB) to the only-copy folder and the Zeus copy, or leave them; C24's "COPIED" covers the pass-2 set only \| AUDIT_PASS2_REST_20261204.md section 3; audit_pass2_rest_work/DATA_GAP_FILES.tsv.gz (1108faa3) \|` |
| P-3 (N-1) | Zeus PSU | `\| — / not placed (infrastructure) \| Owner 2026-11-24: "Let's document that the Zeus crashes is PSU. I have an undersized PSU that's why"; 2026-11-27: "the reason for the reboot was an underpowered PSU" (core limit withdrawn). Standing: card runs while the owner games on VM100 need his word first \| RECORDED (owner's diagnosis, not measured). Next: owner: whether a PSU replacement belongs on this list \| NOTE_zeus_crash_cause_psu_20261124.txt; OWNER_CORRECTION_core_limit_PSU_20261127.txt \|` |
| P-4 (N-2) | Data length, 1992 backfill | `\| — / scraper track (6-P2) \| Owner 2026-11-23: "WHY are we only using the last 5 years?" and "Is it enough data to extract?"; 2026-11-26: complete public history, "as far back as we can", all draws from 1992-04-13 into the dataset when the scraper is built, no draw-method or source tag (PLAN_ITEM7_v1 R16 :256, :319, :564). Which steps train on which years today is not recorded in a row \| OPEN. Next: (1) write down which date range Steps 3-5, the walk-forward and the gate use now; (2) carry the 1992 backfill and no-tag rule into the scraper rows \| OWNER_DIRECTION_full_history_rank_evening_20261123.txt:2; OWNER_RULING_e2e_Q1_20261123.txt:3; OWNER_RULING_next_work_20261126.txt:5-16 \|` |
| P-5 (N-3) | v4.2 terms | `\| — / item 4 (with B4) \| Owner 2026-11-22: the S107/S108 removals "were probably premature" (code looked at slivers of the seed space); locals kept (BRIEF_STAGE1_STAGE2 :71). Left open: revisit the v4.2 terms and the removed data points once a full-search survivor pool exists \| OPEN. Next: when a full-search pool exists \| skipsw_session/OWNER_NOTE_step2_v42_terms_20261122.txt:2-3 \|` |
| P-6 (N-4) | Backup rules | Add to C18 (`:212`): `[owner 2026-12-02 16:03-16:38: keep .claude/settings.local.json in the backup; worktree untracked data/ saves only .md and .sh (s40 rule); dataset files and .s172_accumulator/ added; first push to tfm-state-private approved; the 282 GB image delete not approved; OWNER_RULING_state_backup_rules_20261202.txt]` |
| P-7 (N-5) | Kamrui key | `\| — / not placed (infrastructure) \| 2026-12-02: the phone's public key was added to Kamrui ~/.ssh/authorized_keys on the owner's "can we fix this" (not a plain yes; flagged as a slip; backup authorized_keys.bak_20261202) \| ACTED, NOT CONFIRMED. Next: owner: keep or reverse \| OWNER_DIRECTION_kamrui_key_20261202.txt \|` |

**Summary of labels.** Part 1: ALREADY RECORDED. Part 2: A8 ALREADY RECORDED (now measured: the whole folder, code
included); `~/piece_matcher_state` and the instruction file NEW (P-1). Part 3: NEW (P-2); C13's
`pwc-offset/logs/parked_capture` fully held (ALREADY RECORDED, now closed for that folder). Part 4: five NEW (P-3 to
P-7); every other owner file ALREADY RECORDED or done. No finding CHANGES A RULING.
