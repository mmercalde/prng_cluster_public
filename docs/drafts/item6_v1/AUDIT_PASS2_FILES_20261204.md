# AUDIT PASS 2: files and folders on VM101 that are not on main (s96b, 2026-12-04)

**Public copy.** The lead removed the appendix and the names of non-TFM home folders (owner 2026-12-04 12:37, asked whether the report should name them: "i don't know"; lead decision: keep them off the public mirror). Full report sha256 `51fa61df552b207bb52cc25814c64a168d76d03ed17335974f8fce0ce1fcfd2b`, kept in `logs/e2e_session/private_20261204/` (git-ignored, in the private state backup).

Task s96b-fspass2, row C16 of `docs/TODO_CONSOLIDATED.md` section 0b. Owner, 2026-12-04 07:03: "I want to make
100% certain NOTHING gets ommitted like self play previously.NOTHING!!!" Main = `549b73a`
(`git rev-parse main` = `549b73a26fd565a8d9551091f399cb1dfb116ca2`, checked at the start of this pass).

Read-only everywhere searched. Nothing was deleted, moved or modified, and nothing was committed, pushed or launched.
No rig, GPU, relay or external service was touched. Files written: this report, plus the pass's working files
(scripts, manifests) in `audit_pass2_work/` next to it in the s96b worktree, which is untracked and not proposed for
landing (its `SHA256SUMS`: `classified.tsv.gz` b46a0f2e, `groups.json` 2c16e704). Scratch copies were in
`/tmp/s96b_work/`. None of these is cited as evidence; every number below can be recomputed from them.

**Key and credential files were not read.** The hasher skipped any path that matched
`/keys?/`, `/.ssh/`, `*.pem`, `*.key`, `id_rsa|ed25519|ecdsa`, `credential`, `secret`, `token`, `.env`, `api_key` or
`/claude-api-agents/` (56 paths skipped, among them `~/agy_trial/keys/*`). `~/claude-api-agents` was not opened.

## Prior record

**Searches run** (on main `549b73a`). Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts`.

- `git grep -l -i -F "<p>" main -- $SC` for: `state_backup`, `tfm_state_backup`, `second audit pass`, `scratch_cleanup`,
  `s91`, `piece_matcher`, `OWNER_RULING`, `git-ignored`, `only copy`, `latest_working_backup`, `e2e_session`.
- `git grep -l -i -F "<p>" main` (whole tree) for: `crucial-bk`, `tfm-state-private`, `state backup`,
  `OWNER_RULING_state_backup_rules`, `OWNER_RULING_backup_push_and_rigs_on`, `unreachable`, and every folder name in
  section 3 (output kept in the working notes; the hits used are quoted in place below).
- Read: `docs/TODO_CONSOLIDATED.md` §0b (lines 106-199, rows A1-C16), `:100`/`:104` (process after landing),
  `:385`/`:452` (accumulator backup policy); `docs/drafts/item6_v1/AUDIT_UNLANDED_WORKTREES_20261204.md` §0, §1, §4,
  "Not searched"; that audit's working files `/tmp/s93b_*` (its scan of 1,093 folders, used to avoid repeating it).

**Documents found that already record the subject:**

- `docs/TODO_CONSOLIDATED.md` §0b row C16: this pass is owed (ignored files outside `docs/`, `tests/`; the named home
  folders; `s91`, `s92`; `~/piece_matcher_project`). Rows C1-C13 name scratch evidence already found; C13 names
  `ch14-learn/data` "2.7 GB ... the only copy, UNVERIFIED", `e2e-grader/data`, `e2e-vote/data`, `pwc-offset/logs/parked_capture`.
  Row C14 names branches to keep; C15 the landing check. The rule at `:179`: nothing is deleted until its row is resolved.
- `docs/TODO_CONSOLIDATED.md:104`: process (owner 2026-11-30, `OWNER_RULING_scratch_cleanup_20261130.txt`): temp folders
  and test copies are deleted after landing, `*_logs` and reports kept.
- `docs/TODO_CONSOLIDATED.md:385`: "`.s172_accumulator/generations/` has no backup policy (unowned) ... only copy of
  certified generations is VM101" (BACKLOG §19). This pass finds the accumulator is now in the state backup (section 2, F2).
- `docs/drafts/item6_v1/AUDIT_UNLANDED_WORKTREES_20261204.md` §4 and "Not searched": the gaps this pass fills.
- **The running state backup is not recorded on main.** `~/bin/tfm_state_backup.sh` (header: "Owner design 2026-12-01
  (chat) and logs/e2e_session/OWNER_RULING_backup_push_and_rigs_on_20261201.txt"), its systemd units, its repository
  `~/tfm_state_backup` and the two owner rulings on it are named by no file on main except the first audit's folder list
  (`git grep` for `crucial-bk`, `tfm-state-private`, `state backup`, both ruling names: no hits).

**Label per item** (section 2): F1 NEW; F2 NEW (the backup tool and rulings are not on main); F3 NEW; F4 NEW except
the folders C16 names (ALREADY RECORDED as unsearched, now searched); F5 ALREADY RECORDED for the C1-C13 folders
(this pass adds sizes and the only-copy test), NEW for the rest; F6 NEW; F7 ALREADY RECORDED (C13), measured here;
F8 ALREADY RECORDED (C16), measured here; F9 NEW. Nothing here CHANGES A RULING.

**Not searched:** the Zeus Proxmox host (including the state backup's copy 1 at `/mnt/crucial-bk/tfm-small-backup`),
ser8 and its archives, the rigs and their CTs, `.127`, the private backup repository on GitHub and the private
repository's branches not fetched, project documents outside the repository. See "Not searched" at the end.

## 0. Method (exact commands)

1. **Main's content.** `git rev-list --objects main | cut -d' ' -f1 | git cat-file --batch-check='%(objecttype) %(objectname)'`
   → 6,021 blob ids in main's history (1,054 commits, not shallow). A file counts as **on main** if its git blob id
   (`sha1("blob <len>\0" + bytes)`, computed by the hasher) is in that set. Main's HEAD tree text (60 MB, every tracked
   file, `git show main:<path>`) is the citation corpus.
2. **Hasher** (`audit_pass2_work/scan.py`): for every file, size, sha256 and git blob id in one read; symlinks hashed
   as their target text; 12 threads; key patterns skipped (above).
   - `scan.py nonrepo` on every top-level entry of `/mnt/scratch` (except `lost+found`) and on 92 home folders that
     hold TFM work (list in `run_home.sh` in the working notes; every non-dot folder in `~` was listed with
     `ls -la ~` and sorted into TFM or not by name): hashes every file not inside a nested git repository and lists
     the repositories it pruned. `/mnt/scratch` top-level loose files and `~` top-level loose files were hashed by list.
   - Main checkout: `git status --porcelain=v1 -z --ignored --untracked-files=all`, every `!!` entry outside `docs/`
     and `tests/` (84,427 entries; 0 untracked, 0 modified).
   - Worktrees and clones: the 1,093 folders of the first audit plus the 6 repositories in `s91`/`s92`
     (1,041 after removing the `~/tfm_worktrees` symlink duplicates and the main checkout):
     `GIT_OPTIONAL_LOCKS=0 git status --porcelain=v1 -z --ignored --untracked-files=all --no-renames`; kept every
     ignored file outside `docs/` and `tests/` (for `s91`, `s92`: every untracked, modified and ignored file), leaving
     out `__pycache__` and `.pytest_cache`. Plus the 28 test repositories under `s92/proof*/`.
   - Nested repositories neither audit covered: the pruned list minus the first audit's folders minus the above = 1,377
     repositories (930 under `~/tfm_test_fixtures/switch_check`, the rest test and mutant workspaces under
     `~/agent_lanes_2026113{0,1}` and `~/tfm_loop_selftest`): every file outside `.git` hashed (1,834,442 entries).
   - Total: 5,103,881 entries hashed, 0 read errors in the final run. (A first run of the nested list was interleaved
     by parallel `find` writes; it was discarded and redone serially.)
3. **Classification** (`cite.py`), for each file whose blob is not in main's history:
   - **cited by main**: (a) its sha256 prefix (8 hex) appears in main's tree; (b) a path suffix of 2 or more parts
     appears in main's tree; (c) a folder containing it, below the worktree or home folder, is named on main
     (absolute path, `~/` form, or a path relative to the tree); (d) its file name appears (weak; not used alone).
   - **copies**: the same sha256 in a different top folder among all hashed files (top folder = worktree root,
     `~/<folder>`, `/mnt/scratch/<folder>`, or the main checkout); also the first audit's 9,330 never-on-main files
     (`/tmp/s93b_scan*.jsonl`).
   - **state backup**: the sha256 is in the working copy of `~/tfm_state_backup` (11,920 files, the backup's copy 2,
     which its README and status file say is pushed to the remote named `backup`; the remote itself was not read).
   - **only copy** = no copy in another top folder, not in the first audit's set, not in the state backup.
4. **Groups** (`group.py`): files grouped by location (main checkout ignored folder; scratch folder; home folder;
   worktree + first folder inside it; nested test repo). Manifest hash = sha256 of the sorted lines
   `"<sha256>  <path>"` of the group's never-on-main files, first 8 hex. The "0b row" column is a token match of the
   group's folder names against section 0b's rows (task ids like `s11k`, worktree names); a match means the row names
   the folder, not that it covers this content. The rows in section 3 were checked by hand; the appendix was not.
5. **Sizes:** `df -h`; `du -sh --apparent-size` on the folders in section 5.
6. **Owner files:** every `OWNER_*` file under `logs/` of the main checkout, sha256, and whether its file name appears
   in main's tree.

Not done in this pass: the 52 unreachable commits named in C16 (not in this task's list); hand-reading of file content
beyond file names, headers and the first lines named in section 2.

## 1. Counts

| Area | Groups | Files never on main | Size | Of which only copy | Size | In state backup |
|---|---|---|---|---|---|---|
| Main checkout, ignored, outside `docs/` `tests/` (`MAIN`) | 133 | 84,048 | 13.49 GB | 68,938 | 12.49 GB | 15,023 |
| `/mnt/scratch`, outside any repository (`SCR`) | 182 | 353,385 | 11.42 GB | 122,544 | 2.76 GB | 37,132 |
| Home folders, outside any repository (`HOME`) | 138 | 256,862 | 59.92 GB | 101,684 | 57.12 GB | 1,107 |
| Worktrees and clones, ignored files outside `docs/` `tests/`; all changes in `s91`/`s92` (`WTIGN`) | 643 | 446,015 | 28.46 GB | 232,844 | 13.72 GB | 8,295 |
| Nested test repositories neither audit covered (`NEST`) | 27 | 175,266 | 4.88 GB | 72,902 | 1.30 GB | 3,950 |

"Only copy" here counts a file once per location even when the same content appears twice in that same folder.
The only-copy totals include 29.8 GB of three old archives in `~`, 23.4 GB of non-TFM files in `~` and 9.0 GB of third-party
files (the 8.4 GB LLM weight file in the main checkout's `models/`, the TestU01 package in `~/Downloads`). These are listed (section 3, F8 and appendix) but not judged. After removing
them and counting each content once, **TFM material not on main, not in the state backup: 462,324 distinct contents,
16.93 GB** (7.81 GB first seen on `/mnt/scratch`, 9.12 GB on `/`). The first audit's never-on-main worktree files add
3,641 contents (0.12 GB) not in that set.

## 2. Findings

**F1 (NEW). Rig fault recorder evidence, cited by open leads, held once.** `~/tfm_worktrees/rig-gpu-fault/logs/`
(1.5 GB on `/mnt/scratch`; git-ignored in that worktree): `rig_fault_rec/` 1.4 GB (runs `20261116_AB`,
`_AB_secured_165728`, `_C`, `_C_secured_175651`, `_D`, `_E`, `20261117_F`, `_G`, `_H`, `allgaps.json`),
`pwc_cache_v1/` 89 MB, `pwc_old_tests/` 34 MB, `rig_gpu_fault_20261115/` 5 MB, `beta_relay/` 6.6 MB. 866 of 876 files
have no copy elsewhere and are not in the state backup (that worktree was not touched in the backup's 7-day window).
Manifest 64b6cab9. Main cites them: `docs/LEADS.md:535` ("`logs/rig_fault_rec/20261116_AB_secured_165728/`"), `:557`
(`20261116_C_secured_175651/`, "`MANIFEST.sha256`, `fault_map.txt`"), `:564` (`20261116_D/`); 11 files on main cite
`logs/rig_fault_rec` (among them `CLAUDE_CODE_REPORT_GCVM_LOCATED_20261116.md`, `CLAUDE_CODE_RUNBOOK_RIG_FAULT_RECORDER_AB.md`);
5 cite `logs/pwc_cache_v1` (`docs/drafts/pwc_cache_reset_v1/README.md`, Beta X-PWC-CACHE-RESET R2). Row A19 names this
worktree only for three relay ledger rows. **No row** for the logs.

**F2 (NEW). The state backup is running but recorded nowhere on main, and it does not cover most of what this pass
found.** `~/bin/tfm_state_backup.sh` (2 `.bak` copies beside it), units `~/tfm_state_backup_units/tfm-state-backup.{service,timer}`
and `tfm-state-backup-shutdown.service`, working copy `~/tfm_state_backup` (its own repository, remote `backup`;
24 commits), status `~/tfm_state_backup.status` (last line 2026-12-04T18:09:56Z `copy1=ok copy2=ok`, size 1.1G),
rulings `logs/e2e_session/OWNER_RULING_backup_push_and_rigs_on_20261201.txt` (4c6a5297) and
`OWNER_RULING_state_backup_rules_20261202.txt` (a4bfa244). None is on main or cited by main (Prior record). The script,
the units and the `.bak` copies have no copy elsewhere on the box; whether copy 1 on the Zeus host holds them was not
checked. **What it covers** (README in `~/tfm_state_backup`): main tree `logs/`, `~/tfm_inbox`, small git-ignored config
of the main tree, the miner ledger, and from each worktree touched in the last 7 days its drafts, uncommitted patch and
small untracked files. **What it leaves out** (its `MANIFEST_EXCLUDED.tsv`, 335 rows): every main-tree ignored data
folder (for example `models/` 9.0 GB, `full_scoring_results/` 2.1 GB, `results_archive/`, `results/`), worktree
`data/` folders, `logs/` inside worktrees, 20 non-git scratch folders by name, and everything this pass found under
`~` and `/mnt/scratch` outside worktrees. The `.s172_accumulator/generations/` files that `TODO_CONSOLIDATED.md:385`
calls unbacked are in it (224 manifest lines). That row's status is stale on this point.

**F3 (NEW). TFM working rules held only in `~/.claude/skills/`.** `lead-handling/`, `tfm-project-facts/`,
`api-credit-agents/`, `synced/`: 242 files never on main, 240 with no other copy, 4.4 MB, manifest 4c77829b, not in the
state backup. CLAUDE.md on main tells every session to read `~/.claude/skills/lead-handling/SKILL.md`; main cites
`skills/tfm-project-facts` in `docs/BACKLOG.md` and two instruction files. Older skill versions `~/tfm_skill_new.md`,
`~/tfm_skill_v2.md` .. `v6.md` are also only here (section 3). **No row.**

**F4 (NEW, except the C16 folders). Run and fault evidence in home folders, cited by main, held once.**
`~/runI_evidence_20261118` .. `~/runQ_evidence_20261119`, `runM2`, `runO2` (1.31 GB only copy in all; cited by
`docs/TFM_SESSION_HANDOFF_20261119.md:99` and `TFM_SESSION_HANDOFF_20261118_ADDENDUM.md`), `~/runCDE_evidence_20261116`,
`~/runFGH_evidence_20261117` (cited by `CLAUDE_CODE_REPORT_GCVM_LOCATED_20261116.md`,
`CLAUDE_CODE_REPORT_RIG_GPU_FAULT_DECODE_20261115.md`), `~/run4_attempt1_20261115_090553`, `~/run4_attempt2_20261115_131154`,
`~/run4_attempt3_20261115_180536` (Run 4 attempt 3 is the attempt credited clean, CLAUDE.md §6 note),
`~/run4_confirm1_fault_20261115_182829` (cited `docs/LEADS.md:502`), `~/worker_log_snapshots` (626 MB, cited
`docs/SESSION_CHANGELOG_20260418_S163KARG_FORENSIC.md:91`), `~/skipsw_blocks` (cited `docs/LEADS.md:681`),
`~/skipsw_survey`, `~/rig_save_20261118`, `~/pause_backup_20261119`, `_20261120`, `_20261121` (152 MB, not cited),
`~/attempt6_riglogs_20260815`, `~/d6_release_grade_20260729`, `~/dashboard_work`, `~/tfm_test_fixtures`,
`~/tfm_loop_selftest`, and the launch scripts at the top of `~` (`skipsw_launch_*.sh`, `run4_full_launch.sh`,
`stage4_*.sh`, `run*_params.json`). Folders C16 names (`~/miner_*`, `~/gate12_*`, `~/backups`, `~/dsh-scratch`,
`~/gemini_reviews`, `~/automation_tb_loop`) hold only-copy files too (section 3); `~/doc_updates_staging` holds none
(its 6 files are on main).

**F5. Main checkout ignored data.** `full_scoring_results/` (623 files, 2.1 GB, all only copy; Step 3 outputs,
the folder name is cited by 72 files on main), `results_archive/` (681 MB), `old_results/` (143 MB), `results/`
(`summaries`, `configs`, `detailed`, `json`, `csv`: 77,463 files, 97 MB; `results/csv` content is in the state backup),
`scoring_chunks/` (53 MB), `harness_npz/` (32 MB; `harness_npz/fixtures/prior_v2_full_schema.npz` is cited
`docs/CLAUDE_CODE_REPORT_SELECTIVITY_PER_SEED_AUDIT.md:104`), `optuna_studies/` (16 MB), `models/reinforcement/`
(49 MB) and the model code backups in `models/`, `.s172_checkpoint/` (50 files), `data/prod_shape_scoping/`,
`data/run*` (some have copies in `~/run*_evidence`), `diagnostics_*`, `llm_proposals/`, `watcher_requests/`,
`dataset_provenance/`, and 182 top-level files (300 MB, `test_survivors_10k.json` 289 MB, `*.db`, `*.tar.gz` phase
archives, `window_optimizer.py.*_bak`, `distributed_config.json.*_bak`, `fix_*.py`, `launch_pool*.sh`,
`launch_s173_*.sh`). `models/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf` (8.4 GB) is a third-party download. The
ignored source-like folders (`agents/`, `scripts/`, `utils/`, `persistent/`, `core/`) hold only `__pycache__` and two
`modules/*.py.bak`. **No row** for any of this.

**F6 (NEW). Non-git scratch records under `~/tfm_worktrees/`.** `_records/` (67 MB; holds
`OWNER_RECORDS_20261123.txt`, 18,081 bytes, 6f9c95a5, a concatenation of 29 owner files that all still exist in
`logs/e2e_session/`, and `inference_bundle_20261125/`, `item4_20261125/`, `tmp_preserve_20261126/`), `_staging/`
(85 MB; `rig_ready/RIG_DAY_OWNER_STEPS_20261126.md` 6e2cb0a3 has no other copy and is not cited), `_proof/` (49 MB
only copy; the folder is cited by 46 files on main), `_review/` (3 MB; C3 names one file in it), `_read/`, `_briefs/`,
and the `_land_*` folders (mostly in the state backup or the first audit). Also `/mnt/scratch` top-level files
(`relay_*_r1.log`, `beta_relay_item4_r2.log`, `ch14part_00..03`, `i4b_solo.log` cited by
`X-ITEM4-STEP2_R2_ALPHA_REVIEW_REQUEST_code.md`, `s11l_list.txt`, `s62p_patchfiles.txt`, `tmp_item4fix_sha.txt`,
`tfm_state_backup_*.log`), `tfm_state_backup_dryrun_s40_final/bare.git` (81 MB only copy), `dsk_*` (DeepSeek trials;
relevance to TFM UNVERIFIED), `tfm_scratch/*`, `tmp_item4c/`. The `s11*_out`, `s6*_scratch`, `s47h`, `s60p`, `s70p`
folders are already named by C1, C3, C9.

**F7 (ALREADY RECORDED, C13; measured).** `~/tfm_worktrees/ch14-learn/data/`: 1,100 files never on main, 2.73 GB;
1,033 files (2.73 GB) have no copy in any other folder searched and are not in the state backup. C13's "only copy,
UNVERIFIED" is now measured as true for this box. Same for `e2e-grader/data` (2,772 only copy, 43 MB), `e2e-vote/data`
(968, 179 MB), `pwc-offset/logs` (1,446, 40 MB). Other large worktree `data/` folders with no row: `run4-prep/data`
1.66 GB, `w3_binding_design/data` 284 MB, `API/...-fix-ll8-beta-r1/data` 360 MB, `API/...-build-ll7-ll8-087bc36/data`
195 MB, `ch14diag-land2/data` 182 MB, `SUB/...-s11k_gradefix5/data` 136 MB (appendix).

**F8 (ALREADY RECORDED as unsearched, C16; measured).** `/mnt/scratch/s91` (2.5 GB) and `s92` (6.7 GB): mostly
clones whose tracked content is on main. Not on main: `s91/s90d_random_sampler.patch` (138,708 B, 9f1348b7),
`s92/s92_random_sampler_r2.patch` (273,887 B, beaf5ec7) (the records of the build that landed as `07e018b`),
`s91/gates/logs/{lineage,practice,trend}_gates.log`, `s91/relay_X-RANDOM-SCREEN_R1.log`,
`s92/relay_X-RANDOM-SCREEN_R2.log`, `s92/s92i_*_G-*.log`, `s92/chain_s92h.log`, `s92/proof*/{RC.txt,run.sh,SHA256_landing.txt,*.log}`
and `proof4/x_lock.{py,out}`. `s92/PRIOR_RECORD_LL12_LL14_20261204.md` is on main. The `s92/proof*` logs' sha256 prefixes
appear on main (7 or 8 per proof folder).

**F9 (NEW). 1,377 nested test repositories were outside both audits** (method step 2). They hold 175,266 files never
on main (4.88 GB), 72,902 with no copy elsewhere (1.3 GB): test and mutant workspaces of item 4c and item 6 lanes
(`~/agent_lanes_20261130/proof4c`, `s12p`, `s22a`, `s12s`, `s12w_4cfix4`, `s24s_item6sync`, `s26*`;
`~/agent_lanes_20261201`; `~/tfm_test_fixtures/switch_check`; `~/tfm_loop_selftest/run_*`). Appendix rows `NEST:`.

## 3. Only-copy material (checked rows)

Columns: never-on-main files / of which only copy / only-copy MB / in state backup / manifest sha256 prefix / cited by
main / section 0b row. Disk: `sdb` = `/mnt/scratch` (`/dev/sdb`), `sda2` = `/` (home and main checkout). Full list:
appendix.

| Path | What | Disk | Never / only | MB | SB | Manifest | Cited by main | 0b row |
|---|---|---|---|---|---|---|---|---|
| `TW/rig-gpu-fault/logs/` | Rig fault recorder runs A-H, PWC cache and old-test logs | sdb | 876 / 866 | 1425.3 | 5 | 64b6cab9 | LEADS.md:535, :557, :564; 11 files cite `logs/rig_fault_rec` | NO ROW (A19 names the worktree for ledger rows only) |
| `~/bin/tfm_state_backup.sh` (+2 .bak), `~/tfm_state_backup_units/` | State backup tool and units | sda2 | 6 / 5; 3 / 3 | 0.1 | 0 | 4a788aee; 3df07835 | not cited | NO ROW |
| `~/.claude/skills/` | lead-handling, tfm-project-facts, api-credit-agents skills | sda2 | 242 / 240 | 4.4 | 0 | 4c77829b | CLAUDE.md; BACKLOG.md (`skills/tfm-project-facts`) | NO ROW |
| `~/run{I,J,K,L,M,M2,N,O,O2,P,Q}_evidence_2026111{8,9}` | Run I-Q evidence (Step 1 rig runs) | sda2 | 194 / 77 | 1308.1 | 97 | per folder, appendix | TFM_SESSION_HANDOFF_20261119.md:99; _20261118_ADDENDUM | NO ROW |
| `~/runCDE_evidence_20261116`, `~/runFGH_evidence_20261117` | GCVM fault runs C-H | sda2 | 43 / 29 | 4.3 | 0 | df004168; ec7cd8cf | GCVM_LOCATED report; RIG_GPU_FAULT_DECODE report | NO ROW |
| `~/run4_attempt{1,2,3}_*`, `~/run4_confirm1_fault_*` | Run 4 attempts and fault confirm | sda2 | 179 / 117 | 32.3 | 40 | e6f97488; 44fe3cd6; 7e12b837; 75cd27ed | LEADS.md:502; STEP1_CREDIT_WAL; RIG_GPU_FAULT instructions | NO ROW |
| `~/worker_log_snapshots/` | Zeus GPU heartbeat event logs | sda2 | 4 / 4 | 625.9 | 0 | 758fccb8 | SESSION_CHANGELOG_20260418_S163KARG_FORENSIC.md:91 | NO ROW |
| `~/miner_ledger_backup_20261118_1834/`, `~/miner_ledger_archive/`, `~/miner_staging/` | Miner ledger copies (backup before Run I release; archive; live staging) | sda2 | 17 / 13 | 146.3 | 1 | 6a73032c; 42b78ece; bafcecd9 | HANDOFF_20261118_ADDENDUM; 12 files cite `miner_ledger_archive` | C16 |
| `~/miner_forensic_20260823/`, `~/miner_forensic_20261118_runI/` | Miner forensic payloads | sda2 | 15,856 / 15,854 | 25.3 | 0 | 669dd798; b1b417b2 | RIG_CRASH_FORENSIC_20260822; HANDOFF_20261118_ADDENDUM | C16 |
| `~/gate12_attempt{3,4,5}_*`, `_riglogs` | Gate 12 attempt evidence | sda2 | 95 / 67 | 51.6 | 25 | appendix | RANGE_MINER_VM101_READS report; RUN4_LAUNCH_CHECKLIST | C16 |
| `~/backups/` | 2025 tree backups (`stable_pre_sieve_20250927_212412.tar.gz` 1.42 GB, `working_current_20250925_184729/`) and one non-TFM folder | sda2 | 220 / 220 | 1516.2 | 0 | f198bd0a | not cited | C16 |
| `~/pause_backup_20261119..21/` | Pause-time backups (PWC backup tgz, diff) | sda2 | 50 / 30 | 152.9 | 0 | appendix | not cited | NO ROW |
| `~/skipsw_blocks/`, `~/skipsw_survey/` | Skip-switch lead blocks and survey | sda2 | 100 / 100 | 0.4 | 0 | bae740ab; 88a3aa5f | LEADS.md:681; NOTE_LEAD_BIDIRECTIONAL_EXCESS | NO ROW |
| `~/attempt6_riglogs_20260815/`, `~/d6_release_grade_20260729/`, `~/dashboard_work/` | Attempt 6 and D6 logs | sda2 | 236 / 207 | 56.1 | 28 | a74ddd72; d5d432cf; a8635fc9 | ATTEMPT6_RIG_LOG_FORENSIC_v1_0; SELECTIVITY report; 36 files cite `dashboard_work` | NO ROW |
| `~/tfm_test_fixtures/`, `~/tfm_loop_selftest/` | Test fixtures, loop self-test runs | sda2 | 5,407 / 3,940 | 40.9 | 0 | b5273cde; 90ff85f8 | READY_ITEM6_DIAGLEVEL; READY_ITEM6_LANE_D | NO ROW |
| `~/cluster_controller/`, `~/cluster_shared/`, `~/plots/`, `~/daily3_analysis/`, `~/logs/` | 2025 code, plots, logs | sda2 | 2,340 / 2,332 | 112.9 | 2 | appendix | DAILY3_CONSUMER_CONTRACT_v1 etc. (`cluster_controller`) | NO ROW |
| Main `full_scoring_results/` | Step 3 full-scoring outputs, Jan-Feb 2026 | sda2 | 623 / 623 | 2108.5 | 0 | 398a2460 | folder name in 72 files | NO ROW |
| Main `results_archive/`, `old_results/`, `results/*`, `scoring_chunks/`, `optuna_studies/`, `harness_npz/` | Run outputs | sda2 | 77,723 / 66,394 | 1021.9 | 11,325 | appendix | SELECTIVITY report:104 (`harness_npz`), CHAPTER_4 (`results_archive`) | NO ROW |
| Main `models/` (without the gguf) | Trained models, model-code backups | sda2 | 287 / 287 | 46.8 | 0 | 487c401a (whole folder) | `models/reinforcement` in 145 files | NO ROW |
| Main top-level ignored files | Data JSON, DBs, phase tarballs, `*_bak`, `fix_*.py`, `launch_*.sh` | sda2 | 214 / 182 | 300.3 | 29 | c29b14ee | 8 by sha, 13 by path | NO ROW |
| `TW/ch14-learn/data/` | Ch14 learn harnesses (L-10..L-15) | sdb | 1,100 / 1,033 | 2726.5 | 0 | 133513fc | SURVEY_CH14_LEARN U5 (on TW/e2e-map); LEADS | C13 |
| `TW/run4-prep/data/` | Run 4 prep test logs | sdb | 412 / 395 | 1657.1 | 8 | 733cbce3 | 2 by path | NO ROW |
| `TW/e2e-map/data/` | e2e map data | sdb | 7,638 / 6,305 | 1345.0 | 9 | c815bd67 | 233 by sha, 914 by path | C12 |
| `TW/_records/`, `TW/_staging/`, `TW/_proof/` | Non-git records, staging, proofs | sdb | 27,311 / 20,902 | 201.4 | 151 | 99fb433d; 6fb9c6a1; 93e744cd | `_proof` folder in 46 files | NO ROW |
| `/mnt/scratch/s91`, `s92` non-clone files | s90d random sampler patches, gate and relay logs, proofs | sdb | 56 / 55 | 1.0 | 0 | 6ee15f71; 303d0c88; 586dddbd; 001de11c; a8482ba3; ad4cc812; 0f697518 | `s92/proof*` by sha | C16 |
| `/mnt/scratch` top-level files | Relay logs, ch14 parts, i4b solo log, lists | sdb | 18 / 15 | 0.1 | 2 | 798c7099 | `i4b_solo.log` by X-ITEM4-STEP2 R2 request | NO ROW |
| `tfm_state_backup_dryrun_s40_final/bare.git` | Backup dry-run bare repository | sdb | 33 / 32 | 80.7 | 0 | 59275ecb | not cited | NO ROW |

**Home top-level loose files, TFM, never on main, no other copy** (sha256 prefix): `run4_full_launch.sh` 7a6e0034
(cited), `skipsw_launch_{i,off,on,on32,on250,thr3030,thr3838,thr4738,thr4738n}.sh` (cited 12 files), `skipsw_outputs_*.py`,
`runI_lower_params.json`, `runI_stripe_st2_s5_params.json`, `runN_full_params.json` (cited), `stage4_env.sh`,
`stage4_launch_base.sh`, `stall_watch.py`, `lastmsg.py`, `rig6600_host_disk_notes_20261115.txt` 8e308c25 (not cited),
`doc_fix_brief_20261117.md`, `CLAUDE.md` (home copy, 66209704), `SESSION_NOTES_20260102.md`, `tfm_skill_new.md`,
`tfm_skill_v2.md`..`v6.md`, `gate12_attempt9_forensic_bundle_20260817.tar.gz` 583fbab3 (cited `docs/BACKLOG.md`),
`hang.log` 617 MB d3bd18f7 (not cited; content not read), `daily3.bin`, `daily3_*.py`, `fantasy5.json`, `fantasy5_scraper.py`,
`discrepancy_scan_*.py`, `gpu_*.py`, `apply_*.py`, `patch_*.py`, `reverse_sieve_*_patch.py`, `sieve_gpu_worker_no_pool_patch.py`,
`rrig6600*` host files, `tfm_state_backup.status`. Full list with hashes: `classified.tsv.gz` rows with path `/home/michael/<name>`.

**Old archives (contents not compared with main):** `~/latest_working_backup.tar.gz` (27,878,490,112 B, 9e0809d0,
2025-09-27; a home-folder archive whose first entries are dotfiles, so it may hold credentials: UNVERIFIED, list
only), `~/prng_COMPLETE_backup_20251130_071404.tar.gz` (487 MB, a55f39bf), `~/backups/stable_pre_sieve_20250927_212412.tar.gz`
(1.42 GB, 2876c66e). None is cited by main.

**`~/Downloads` TFM files not on main:** `S172_WINDOW_ANCHOR_BRIEF_I_REPORT.md` 28b5b017, `SESSION_CHANGELOG_20260811_CLEANTREE_ADMISSION.md`
e3974be5, `f1_lease_origin_20260811/` (4 files, 78c36079), `prerun.patch` 0ceeb517, `enhanced_gpu_model_id.py`,
`gpu_scanner_cupy.py`, `audit_zeus_docs.sh`, `PRNG_Classification_Workflow.pdf` 516d6211. Four other TFM documents in
`~/Downloads` are on main.

## 4. Owner ruling files

All 127 `OWNER_*` files under the main checkout's `logs/` are git-ignored; none is in main's history. 119 in
`logs/e2e_session/`, 8 in `logs/skipsw_session/`. **All 127 are in the state backup** (copy 2 working copy, by sha256).
112 are named by a file on main; **15 are not** (marked). Eight `OWNER_*` files tracked on main are a different set
(`docs/drafts/loop_v1/registry_repair_land_20261125/OWNER_*.txt` and others) and are not listed. A concatenation of 29
of these files is `TW/_records/OWNER_RECORDS_20261123.txt` (F6).

| Folder | File | Bytes | sha256 | Cited on main (name hits) |
|---|---|---|---|---|
| e2e_session | `OWNER_CORRECTION_core_limit_PSU_20261127.txt` | 596 | 86b13355 | 2 |
| e2e_session | `OWNER_DELEGATION_retire_test_prediction_generator_20261202.txt` | 594 | a51fd386 | 1 |
| e2e_session | `OWNER_DIRECTION_any_window_20261123.txt` | 175 | 11c67622 | 4 |
| e2e_session | `OWNER_DIRECTION_autonomy_switches_20261123.txt` | 332 | 8ad4db5b | 7 |
| e2e_session | `OWNER_DIRECTION_full_history_rank_evening_20261123.txt` | 576 | 7754f9e3 | **NOT CITED** |
| e2e_session | `OWNER_DIRECTION_kamrui_key_20261202.txt` | 481 | 98c349c8 | **NOT CITED** |
| e2e_session | `OWNER_DIRECTION_learning_loop_team_20261123.txt` | 786 | 46ec123b | 6 |
| e2e_session | `OWNER_DIRECTION_mask_plan_and_switches_20261123.txt` | 1267 | de58f0a6 | 1 |
| e2e_session | `OWNER_DIRECTION_ml_adjusts_window_20261123.txt` | 164 | f731962a | 2 |
| e2e_session | `OWNER_DIRECTION_ml_device_20261123.txt` | 197 | 73a0b44f | 7 |
| e2e_session | `OWNER_DIRECTION_nn_card_packing_20261127.txt` | 907 | bbe89209 | 6 |
| e2e_session | `OWNER_DIRECTION_reboot_then_lane1_20261201.txt` | 401 | 6eafdc21 | **NOT CITED** |
| e2e_session | `OWNER_DIRECTION_selfplay_nn_20261123.txt` | 234 | b50690b9 | 3 |
| e2e_session | `OWNER_DIRECTION_step0_before_item6_20261128.txt` | 445 | ccadc31e | 10 |
| e2e_session | `OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` | 478 | df62b62d | 26 |
| e2e_session | `OWNER_GO_cheap_screen_20261123.txt` | 337 | 0bdc6cf8 | 4 |
| e2e_session | `OWNER_GO_commit_to_repo_20261123.txt` | 1035 | 1e56ab27 | **NOT CITED** |
| e2e_session | `OWNER_GO_counted_grade_20261123.txt` | 276 | a79f5c13 | 3 |
| e2e_session | `OWNER_GO_followups_20261123.txt` | 368 | 005d9a5c | 2 |
| e2e_session | `OWNER_GO_gpu_fixture_checks_20261123.txt` | 236 | c8580b18 | 2 |
| e2e_session | `OWNER_GO_lane1_after_reboot_20261201.txt` | 316 | dce1951d | 5 |
| e2e_session | `OWNER_GO_macro_one_card_timing_20261124.txt` | 2073 | 7a66e11f | 5 |
| e2e_session | `OWNER_GO_piece_matcher_practice_streams_20261123.txt` | 703 | aac398d8 | 1 |
| e2e_session | `OWNER_GO_run_I_20261123.txt` | 646 | 85da7515 | 5 |
| e2e_session | `OWNER_GO_run_I_20261126.txt` | 163 | 0f200be2 | 2 |
| e2e_session | `OWNER_GO_step3_full_runH_20261123.txt` | 242 | 3b260302 | 1 |
| e2e_session | `OWNER_GO_step3_smoke_runH_20261123.txt` | 370 | 824fd2a5 | 1 |
| e2e_session | `OWNER_GO_vote_and_selfplay_20261123.txt` | 351 | b817fb13 | 2 |
| e2e_session | `OWNER_GO_wf_sieve_on_block0_20261124.txt` | 802 | 53de14bf | 5 |
| e2e_session | `OWNER_GO_wf_smoke_20261124.txt` | 890 | 045681a4 | 4 |
| e2e_session | `OWNER_GO_wf_target_hits_block0_20261124.txt` | 747 | 15f3c9d8 | 3 |
| e2e_session | `OWNER_INTENT_piece_matcher_mask_ml_20261123.txt` | 525 | 7c9317a8 | **NOT CITED** |
| e2e_session | `OWNER_NOTE_beta_input_Q1_20261123.txt` | 173 | b0ffbb44 | 1 |
| e2e_session | `OWNER_NOTE_rigs_ready_20261123.txt` | 305 | f31b7996 | 1 |
| e2e_session | `OWNER_RECORD_evening_20261201.txt` | 1663 | 5a08014d | 1 |
| e2e_session | `OWNER_RECORD_selfplay_evening_20261203.txt` | 2068 | 0aa8626d | 1 |
| e2e_session | `OWNER_RULINGS_pending_list_20261124.txt` | 5765 | 4f78a1f6 | 54 |
| e2e_session | `OWNER_RULING_W2_step6_survivor_source_20261127.txt` | 1099 | fdd533b3 | 7 |
| e2e_session | `OWNER_RULING_architecture_reference_20261128.txt` | 1002 | 4c2ba04d | 40 |
| e2e_session | `OWNER_RULING_b17_ramdisk_same_batch_20261202.txt` | 1551 | 730986c9 | 11 |
| e2e_session | `OWNER_RULING_backup_push_and_rigs_on_20261201.txt` | 544 | 4c6a5297 | **NOT CITED** |
| e2e_session | `OWNER_RULING_benching_switch_20261126.txt` | 2307 | 8d98d6f7 | 15 |
| e2e_session | `OWNER_RULING_beta_rounds_item3_r3_guard_r2_20261128.txt` | 299 | 8bfc58e8 | 5 |
| e2e_session | `OWNER_RULING_beta_send_if_green_20261202.txt` | 341 | ba262262 | 2 |
| e2e_session | `OWNER_RULING_brief2_goes_ahead_20261123.txt` | 479 | dbcf82a6 | 5 |
| e2e_session | `OWNER_RULING_ch14diag_R2_20261125.txt` | 979 | 503e8d16 | 7 |
| e2e_session | `OWNER_RULING_defaults_20261123.txt` | 1030 | d7f587a8 | 23 |
| e2e_session | `OWNER_RULING_docs_commit_evening_20261201.txt` | 302 | 33e0c5ef | **NOT CITED** |
| e2e_session | `OWNER_RULING_docs_sync_20261129.txt` | 796 | a730c9e5 | 1 |
| e2e_session | `OWNER_RULING_e2e_Q1_20261123.txt` | 585 | f2e5bc3a | 9 |
| e2e_session | `OWNER_RULING_evening_diagnostics_frontier_20261130.txt` | 1142 | 470fe39e | 9 |
| e2e_session | `OWNER_RULING_file_hash_policy_20261202.txt` | 3920 | 36ec3e5b | 16 |
| e2e_session | `OWNER_RULING_fixture_commits_20261125.txt` | 759 | bd6c8578 | 8 |
| e2e_session | `OWNER_RULING_gemini_role_20261126.txt` | 965 | 402d3bf9 | 1 |
| e2e_session | `OWNER_RULING_grading_land_auth_20261130.txt` | 596 | 3ee45854 | 4 |
| e2e_session | `OWNER_RULING_grading_link_20261128.txt` | 340 | 65c3ddc7 | 22 |
| e2e_session | `OWNER_RULING_guard_beta_code_round_20261128.txt` | 220 | 5582e6a3 | 3 |
| e2e_session | `OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` | 556 | d285257e | 3 |
| e2e_session | `OWNER_RULING_item3_beta_r3_20261127.txt` | 377 | 0b62bbe3 | 2 |
| e2e_session | `OWNER_RULING_item3_no_beta_r4_20261128.txt` | 378 | 8f900144 | 5 |
| e2e_session | `OWNER_RULING_item3_scope_20261127.txt` | 1016 | 42d53291 | 33 |
| e2e_session | `OWNER_RULING_item4_20261125.txt` | 570 | 44c6f151 | 5 |
| e2e_session | `OWNER_RULING_item4_scope_20261128.txt` | 292 | 081f9dd9 | 21 |
| e2e_session | `OWNER_RULING_item4c_and_offon_20261129.txt` | 1139 | 87577455 | 20 |
| e2e_session | `OWNER_RULING_item4c_compare_failure_20261130.txt` | 586 | bc78cad2 | 22 |
| e2e_session | `OWNER_RULING_item6_build_after_r3_20261130.txt` | 726 | 1769a1f9 | 11 |
| e2e_session | `OWNER_RULING_item6_no_beta_r2_20261201.txt` | 846 | 99e89cb1 | 4 |
| e2e_session | `OWNER_RULING_item6_questions_20261130.txt` | 1321 | 29288e06 | 11 |
| e2e_session | `OWNER_RULING_item7_finish_line_20261201.txt` | 837 | e698722e | 3 |
| e2e_session | `OWNER_RULING_item7_plan_v2_beta_20261201.txt` | 554 | 81020e10 | 3 |
| e2e_session | `OWNER_RULING_item7_plan_v3_20261201.txt` | 597 | 4ecd6c8a | 3 |
| e2e_session | `OWNER_RULING_item7_q10_retrain_policy_20261201.txt` | 797 | 4e8cc42c | 1 |
| e2e_session | `OWNER_RULING_item7_q11_launch_20261201.txt` | 614 | eb55168e | 3 |
| e2e_session | `OWNER_RULING_item7_q12_apply_and_gpu_20261201.txt` | 936 | dca16bc8 | 7 |
| e2e_session | `OWNER_RULING_item7_q1_gate_slice_20261201.txt` | 1166 | c0a7a7d6 | 5 |
| e2e_session | `OWNER_RULING_item7_q2_bootstrap_20261201.txt` | 662 | 5e28ba40 | 2 |
| e2e_session | `OWNER_RULING_item7_q3_primary_k_20261201.txt` | 276 | 432113ea | **NOT CITED** |
| e2e_session | `OWNER_RULING_item7_q4_alpha_20261201.txt` | 263 | 7ca5f363 | 3 |
| e2e_session | `OWNER_RULING_item7_q5_rollback_20261201.txt` | 474 | af2b3493 | 1 |
| e2e_session | `OWNER_RULING_item7_q6_stop_20261201.txt` | 801 | 2e17c026 | 5 |
| e2e_session | `OWNER_RULING_item7_q7_allowlist_20261201.txt` | 734 | 5d69f110 | 7 |
| e2e_session | `OWNER_RULING_item7_q8_retrain_20261201.txt` | 498 | 5f8b1eb1 | 1 |
| e2e_session | `OWNER_RULING_item7_q9_regime_20261201.txt` | 832 | 8c32fe26 | **NOT CITED** |
| e2e_session | `OWNER_RULING_item7_v3_d1_pass_closes_slice_20261201.txt` | 725 | 9be0553c | 7 |
| e2e_session | `OWNER_RULING_item7_v3_d2_retrain_cadence_20261201.txt` | 1073 | f18da3d1 | 2 |
| e2e_session | `OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt` | 1210 | 444a410a | 12 |
| e2e_session | `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt` | 669 | ab6981dc | 25 |
| e2e_session | `OWNER_RULING_land_step23_and_hash_fixpass_20261202.txt` | 739 | 4c710529 | 2 |
| e2e_session | `OWNER_RULING_lift_baremetal_address_rule_20261201.txt` | 617 | b1199813 | 5 |
| e2e_session | `OWNER_RULING_ll6_land_after_test_fixes_20261125.txt` | 660 | 32beae64 | 2 |
| e2e_session | `OWNER_RULING_ll78_plan_20261126.txt` | 926 | 47853ba9 | 13 |
| e2e_session | `OWNER_RULING_next_work_20261126.txt` | 6560 | a29bc051 | 47 |
| e2e_session | `OWNER_RULING_no_manual_approval_20261130.txt` | 1943 | 269c4698 | 40 |
| e2e_session | `OWNER_RULING_o6_automatic_20261201.txt` | 729 | 0bcac032 | 11 |
| e2e_session | `OWNER_RULING_observation_console_20261130.txt` | 617 | c19384a8 | 6 |
| e2e_session | `OWNER_RULING_outcome_log_before_item6_20261130.txt` | 879 | d11e4012 | 16 |
| e2e_session | `OWNER_RULING_phone_outside_ports_20261202.txt` | 442 | 2d1a468a | **NOT CITED** |
| e2e_session | `OWNER_RULING_record_training_input_on_20261129.txt` | 347 | e95e9f96 | 8 |
| e2e_session | `OWNER_RULING_remove_baremetal_profile_20261201.txt` | 569 | dcc6e2d2 | 2 |
| e2e_session | `OWNER_RULING_rig6600_amdgpu_loadfile_20261201.txt` | 420 | 15513842 | 6 |
| e2e_session | `OWNER_RULING_s90_landing_20261204.txt` | 1779 | cff1c000 | 15 |
| e2e_session | `OWNER_RULING_scratch_cleanup_20261130.txt` | 705 | e8ba11fe | 2 |
| e2e_session | `OWNER_RULING_selfplay_contract_not_binding_20261123.txt` | 424 | 2b3ae138 | 11 |
| e2e_session | `OWNER_RULING_ser8_addr_fixes_20261201.txt` | 534 | b6051b8d | **NOT CITED** |
| e2e_session | `OWNER_RULING_state_backup_rules_20261202.txt` | 1078 | a4bfa244 | **NOT CITED** |
| e2e_session | `OWNER_RULING_step06_test_runbook_20261201.txt` | 579 | 8d54de38 | 6 |
| e2e_session | `OWNER_RULING_step06_three_runs_20261203.txt` | 2982 | 783b2866 | 20 |
| e2e_session | `OWNER_RULING_step0_build_20261128.txt` | 890 | bb002913 | 30 |
| e2e_session | `OWNER_RULING_step23_default_follow_20261202.txt` | 711 | 16ea968a | 9 |
| e2e_session | `OWNER_RULING_step23_faults_first_20261201.txt` | 440 | fcad27ce | 16 |
| e2e_session | `OWNER_RULING_step5_go_ch14_beta_holds_20261123.txt` | 256 | 00c318c4 | 4 |
| e2e_session | `OWNER_RULING_switch_registration_order_20261125.txt` | 1194 | bddedbff | 13 |
| e2e_session | `OWNER_RULING_todo_bring_current_20261201.txt` | 697 | beb069bc | 4 |
| e2e_session | `OWNER_RULING_todo_check_land_20261201.txt` | 317 | a0555234 | **NOT CITED** |
| e2e_session | `OWNER_RULING_todo_landing_check_and_dupes_20261201.txt` | 640 | d898dc6e | 2 |
| e2e_session | `OWNER_RULING_watcher_applied_record_20261130.txt` | 1069 | a12dceb8 | 20 |
| e2e_session | `OWNER_YES_item3_and_registry_part1_20261125.txt` | 172 | 9c906e63 | **NOT CITED** |
| e2e_session | `OWNER_YES_registry_part2_20261125.txt` | 524 | 07c9db34 | **NOT CITED** |
| e2e_session | `OWNER_YES_three_exchange_records_20261125.txt` | 425 | 68574ab1 | 3 |
| skipsw_session | `OWNER_DIRECTION_e2e_20261122.txt` | 736 | dd1a7bd8 | 4 |
| skipsw_session | `OWNER_NOTE_step2_v42_terms_20261122.txt` | 715 | 584cb870 | 1 |
| skipsw_session | `OWNER_OVERRIDE_runG_thr3838.txt` | 287 | cecde92f | 3 |
| skipsw_session | `OWNER_OVERRIDE_runH_thr3030.txt` | 239 | d0142eb2 | 5 |
| skipsw_session | `OWNER_OVERRIDE_runI_cap.txt` | 555 | e6da5044 | 8 |
| skipsw_session | `OWNER_RULING_baseline_3030_20261122.txt` | 516 | cdeaefeb | 4 |
| skipsw_session | `OWNER_RULING_step2_O1_20261122.txt` | 299 | be989c63 | 3 |
| skipsw_session | `OWNER_RULING_step2_O2_20261122.txt` | 483 | 67b189b8 | 2 |

## 5. Sizes, disks, free space

`df -h` at the time of this pass:

| Mount | Device | Size | Used | Free | Use |
|---|---|---|---|---|---|
| `/` (home, main checkout, `~/.local/state/api-agents/worktrees`) | `/dev/sda2` | 916G | 464G | 406G | 54% |
| `/mnt/scratch` (`~/tfm_worktrees` is a symlink to `/mnt/scratch/tfm_worktrees`) | `/dev/sdb` | 388G | 336G | **33G** | **92%** |
| `/boot/efi` | `/dev/sda1` | 511M | 6.1M | 505M | 2% |

`du -sh --apparent-size` of folders that hold only-copy material (disk in brackets): main checkout `models/` 8.5G,
`full_scoring_results/` 2.0G, `results_archive/` 651M, `results/` 98M, `logs/` 901M (in the state backup), `.git` 2.5G
[sda2]; `TW/rig-gpu-fault/logs` 1.5G, `TW/ch14-learn/data` 2.7G, `TW/run4-prep/data` 1.6G, `TW/e2e-map/data` 1.7G,
`TW/_records` 178M, `TW/_staging` 103M, `TW/_proof` 147M, `TW/_review` 4.8M, `TW/_read` 3.8M, `TW/_briefs` 123K,
`/mnt/scratch/s91` 2.5G, `s92` 6.7G [sdb]; `~/runI..Q_evidence` 1.27G in all (runO 668M), `~/runCDE_evidence` 4.4M,
`~/runFGH_evidence` 7.5M, `~/run4_attempt1..3` 48M, `~/run4_confirm1_fault` 3.1M, `~/worker_log_snapshots` 597M,
`~/backups` 1.5G, `~/miner_ledger_backup_20261118_1834` 101M, `~/miner_ledger_archive` 68M, `~/miner_staging` 139M,
`~/miner_forensic_*` 28M, `~/gate12_attempt*` 52M, `~/pause_backup_*` 146M, `~/attempt6_riglogs` 23M,
`~/d6_release_grade` 30M, `~/dashboard_work` 2.9M, `~/tfm_test_fixtures` 152M, `~/tfm_loop_selftest` 2.0G,
`~/agent_lanes_20261130` 33G, `~/agent_lanes_20261201` 19G (mostly clones and test copies), `~/cluster_controller` 42M,
`~/cluster_shared` 9.2M, `~/plots` 24M, `~/.claude/skills` 6.1M, `~/bin` 103K, `~/tfm_state_backup` 1.2G,
`~/.local/state/api-agents/worktrees` 13G [sda2]. Old archives: 27.9G + 487M + 1.42G [sda2].

## 6. Proposed backup list

A proposal only. Nothing was copied. Where the copy goes is the owner's call; `/mnt/scratch` has 33 GB free, and a
copy on the same box is not a backup. The state backup's copy 1 destination (Zeus host `/mnt/crucial-bk`) was not
checked for free space.

| Tier | Content | Size (one copy per sha256) |
|---|---|---|
| 1 | Records and tools with no off-box copy: F2 backup tool and units; F3 `~/.claude/skills` and `~/tfm_skill_*.md`; F6 `TW/_records`, `_staging`, `_proof`, `_review`, `_read`, `_briefs`, `/mnt/scratch` top-level files; F8 `s91`/`s92` patches, logs, proofs; `~/Downloads` TFM files; home top-level TFM scripts and notes | 0.85 GB, 22,913 files (617 MB of it is `~/hang.log`) |
| 2 | Cited evidence: F1 `rig-gpu-fault/logs`; F4 run, fault, ledger, forensic and gate 12 folders in `~`; `~/worker_log_snapshots`; F7 `ch14-learn/data`, `e2e-grader/data`, `e2e-vote/data`, `pwc-offset/logs` | 5.15 GB, 16,483 files |
| 3 | All other TFM content not on main and not in the state backup (main-checkout run outputs F5, worktree `data/` and `logs/`, lane and proof `work/` folders, nested test repositories F9) | 10.94 GB, 422,928 files |
| Total TFM | `classified.tsv.gz` rows with category TFM, not in state backup, first path per sha256 (`tally.py`) | **16.93 GB, 462,324 files** (+0.12 GB, the first audit's never-on-main worktree files) |
| Also | `git bundle --all` of the main checkout's repository: keeps every local branch, tag and reflog-reachable commit (C14 branches; the 52 unreachable commits are not in a bundle) | about 2.5 GB (`.git`) |
| Optional | Old archives `latest_working_backup.tar.gz`, `prng_COMPLETE_backup_20251130_071404.tar.gz`, `backups/stable_pre_sieve_*.tar.gz` (may hold credentials; review before copying off the box) | 29.8 GB |
| Not proposed | Third-party downloads (LLM gguf 8.4 GB, TestU01) and non-TFM files | 32.4 GB |

Tiers are computed per file by path pattern (`tiers.py` in `audit_pass2_work/`); each content counts once, in the
tier of the first path seen. The three tiers add up to the total.

## Not searched

- **Out of reach from this session:** ser8 and its archives; the Zeus Proxmox host (including the state backup's
  copy 1 at `root@192.168.3.128:/mnt/crucial-bk/tfm-small-backup`, per the script's header); the three rigs and their
  CTs; `.127` (Zeus bare-metal, not booted); the private backup repository (`backup` remote) and the private TFM
  repository's branches not fetched here; project documents outside the repository.
- The 52 unreachable commits (C16; not in this task's list).
- File content beyond names, sizes, hashes, headers and first lines; no file was hand-diffed. Citation by name, path or
  sha256 prefix can miss citations that use other wording and can over-count generic names.
- `~/piece_matcher_project` content (by instruction): 6.4 GB, 1,188 files in 52 folders (6.1 GB in `data/`, 302 files
  outside it), no `.git` at any depth to 3, so not in git; no folder of that name elsewhere under `/` or `/mnt/scratch`
  to depth 4; no file hashed, so a second copy by content was not tested. Related: `~/piece_matcher_state` (140 MB),
  `~/Downloads/piece_matcher_docs.tar.gz` (248,771 B), `~/PIECE_MATCHER_CLAUDE_CODE_INSTRUCTION_v1_2.md`, branch
  `pm-record` (A8).
- Non-TFM home folders (names removed from this public copy) were listed by name only and not hashed. Dot folders other than `~/.claude/skills` and the api-agent worktrees were not searched.
- 56 paths skipped by the key pattern (36 under `~/agent_lanes_20261130`, 12 under `TW/sub`, 6 under
  `~/cluster_controller`, 2 `~/agy_trial/keys/*`); `~/claude-api-agents` (by instruction).
- `lost+found` on `/mnt/scratch` (root-owned).
- Fixture repositories nested inside the first audit's worktrees under `data/` or `logs/` that are themselves
  git-ignored were hashed as ignored files of their parent worktree, not as repositories.

## Appendix

Removed from this public copy by the lead (2026-12-04): the per-group table, about 900 lines. The full report is kept off the public mirror.
