# B46 clean-up list, 2026-12-08 (task s139c, rows B46, C65, C70 and the CLEANUP rows)

Read-only. Nothing deleted, moved or launched. Measured 2026-12-08 on VM101.
For the owner's yes, row by row.

## Prior record

Searches run (repo at `6b7f2c3`):
- `grep -lE "B46|CLEANUP_LIST|clean-up list"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`,
  `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`: hit only `docs/TODO_CONSOLIDATED.md`.
- `grep -rlE "B46|CLEANUP_LIST_2026"` over `docs/exchange/`: no hit.
- `grep -rlE "B46|CLEANUP_LIST_2026|s102c"` over `docs/drafts`, `docs/*.md`: `todo_recount_20261207/APPLY_REPORT.md`,
  `STATUS_A.md`, `item6_v1/READY_S100R3_AUDIT_ROWS_20261205.md`, `TODO_CONSOLIDATED.md`.
- Off git, read by line: `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:70-75`;
  `TW/s102c/CLEANUP_LIST_20261205.md` (headings); `~/tfm_only_copy_20261204/pass6_20261205/` (summary files);
  `~/bin/tfm_state_backup.sh:74-86,600-710`.

Found:
- `docs/TODO_CONSOLIDATED.md:226` B46, `:369` C65, `:374` C70; CLEANUP id list:
  `docs/drafts/todo_recount_20261207/APPLY_REPORT.md:160-161` (69 rows; §3 `:514` at `f2da380` is now `:561`).
- `docs/BACKUP_RECORD_20261204.md` §1 (#1-#7), §7 pass 3, §8 pass 4, §9 pass 5.
- An earlier B46 list: `TW/s102c/CLEANUP_LIST_20261205.md` (task s102c, 2026-12-05). Not on main.
- Pass 6 (2026-12-05 08:02, `~/tfm_only_copy_20261204/pass6_20261205/`, ZEUS_COPY_OK): not in BACKUP_RECORD.
- Owner 2026-12-05 07:27 (remove 171 SAFE folders), 07:38 (pass 6), 08:04 (finished scratch work may go;
  pending stays), 08:08 (batch 2: all of `/mnt/scratch` but 7 TW folders and the 11 branch worktrees).
  Ruling file only; not on main.
- Owner 2026-12-05 06:41: personal folders and `*.env`/key files: do not touch (outside this list).

Labels:
- Removals of 2026-12-05 (batches 1-2) and pass 6: ALREADY RECORDED (ruling `:72-75`, s102c list).
  Not recorded on main: B46 and C70 still read "94 %/96 % full". Status, not a finding.
- This list: NEW (the follow-up B46 asks for). No item CHANGES A RULING.

Not searched: the Zeus host and SER8 copies (not re-hashed today), the private repository,
project files outside the repo, the session handoff (not on disk). Owner personal folders not opened.

Abbreviations: TW = `/mnt/scratch/tfm_worktrees` (`~/tfm_worktrees` is a link to it).
API = `~/.local/state/api-agents/worktrees`. OC = only-copy archive `only_copy_20261204.tar.zst` (BR #3).
P3/P4/P5 = BR §7/§8/§9 items. P6 = pass 6 archives (`S0n_small_folders`, `F_*`). SB = 2-hourly state backup
(git worktrees touched in 7 days: tracked diff + untracked files < 5 MB; non-git folders and ignored files: no).
"on main n/m" = n of m changed or untracked files byte-equal to `main:<path>`. Sizes: `du -sh`, 2026-12-08.
"gone 12-05" = removed by the owner's batches of 2026-12-05.

## The list

### A. The 70 CLEANUP rows (69 of APPLY_REPORT + C70)

| Row | Path | Exists | Size | Content lives now | Rec |
|---|---|---|---|---|---|
| A20 | SUB/...-s55b,s56x,s58l,s59x,s60l,s61l | no | - | P3-2 `g08_launcher_v1`; P4-13; code `~/claude-api-agents` 9d00c9d | ask (row's archive/drop question stays) |
| A23 | main `.git` blob 6aa35ac | yes | in pack | P3-20 bundle + `blobs/` | delete (let gc drop) |
| A25 | main `.git` snapshot 5e3e78c | yes | in pack | P3-18 bundle + `git_reflogs_20261204` | delete (let gc drop) |
| B46 | this list | - | - | - | closes on the owner's answer |
| B53 | main `.git` unreachable (3,834 objs, `fsck --no-reflogs`) | yes | in pack | P3-16 bundle + reflogs | delete (let gc drop) |
| B54 | superseded objects U2-G5 | yes | in pack | main (later form); P3-16 | delete with B53 |
| B56 | D6-D8 4fbd3a6, eae338f, 7c6dc60 | no (not in main or pwc-offset `.git`) | - | `TW/pwc-offset/logs/stage2b_mutants/*.keep`; OC | close (record) |
| B102 | main `git worktree` registrations | 410 (207 prunable) | 0 | registrations only | delete (`git worktree prune`; owner runs) |
| C13 | TW/anchor-brief2, ch14-learn, e2e-grader, e2e-vote, pwc-offset data | yes | 62M, 2.7G, 948M, 387M, 144M | OC + P3-3 + P6 `S02`; untouched since 11-24 | ask (durable home = OC?) |
| C14 | 15 local branches + 11 TW branch worktrees | yes | see C | P3-16 bundle; OC; P6 | ask; `s172-bp-r3-review`: delete (in 27ae7a9) |
| C17 | TW/rig-gpu-fault | no (gone 12-05) | - | OC; P6 `S02` | close |
| C18 | `~/bin/tfm_state_backup.sh` + units | yes | - | live; P3-8, P3-17, P4-18 | keep |
| C19 | `~/.claude/skills` | yes | 6.6M | live; OC; P3-7 | keep |
| C20 | `~/run{CDE..Q}_evidence_*`, `~/run4_*`, `~/gate12_attempt*`, `~/worker_log_snapshots`, `~/skipsw_blocks`, miner folders, `~/attempt6_riglogs_20260815`, `~/d6_release_grade_20260729` | yes | 1.3G + 598M + 52M + 295M | OC; P3-12 (ledger); no change after 12-05 | keep (cited); row can close |
| C21 | main checkout ignored: `full_scoring_results`, `results_archive`, `old_results`, `results`, `models/reinforcement`, `optuna_studies`, `harness_npz` | yes | 2.0G, 651M, 137M, 327M, 49M, 16M, 32M | OC (not re-hashed); partly SB | ask (owner: which to keep) |
| C22 | TW/_records, _staging, _proof, _review; /mnt/scratch/s91, s92 | no (gone 12-05) | - | reports+manifests on main; OC; P3-10; P4-14; P6 `S01/S02` | close |
| C23 | `~/tfm_test_fixtures`, `~/tfm_loop_selftest` | yes | 303M, 7.7G | P4-15, P4-16 to 12-04 23:00; later files NO COPY | ask |
| C24 | 16.93 GB not on main (aggregate) | - | - | OC + P3-P6 | close (backups done) |
| C26 | API top-level run files (539) | yes | 5.5M | live; P3-5; SB (recent) | keep; row can close |
| C27 | SUB top level | no (gone 12-05) | - | OC; P6 | close |
| C28 | TW loose `land-step23-final.paths`, 2 links | no | - | OC | close |
| C29 | API/20261125-204218-postland-ll6-2384024 | yes | 161M | OC ("none absent"); `daily3*.json` NOT READ | ask |
| C30 | TW/miner-stall-tools | no (gone 12-05) | - | OC (not re-hashed) | close |
| C31 | TW/_scratch_h4, run4-prep-tools | no (gone 12-05) | - | superseded by 5c0e8d2 / main; OC | close |
| C32 | TW/_briefs | yes | 732K | OC; P4-14; files after 12-05 NO COPY | keep (live templates) |
| C33 | TW/_scratch_s90dx | no (gone 12-05) | - | OC; P4-7; P6 `S02` | close |
| C34 | TW/_tmp_s13b | no (gone 12-05) | - | OC; P6 `S02` | close |
| C35 | TW/_scratch_a3v4 | no (gone 12-05) | - | OC; P6 `S02` (`.env` not copied, owner 06:41) | close |
| C36-C55 | SUB/s6b..s7c, s11a-s11g, s47h, s53f, w2gate_runs (20 rows) | no (SUB gone 12-05) | - | OC; P3-6 `g14`; P4-6 (C55); P6 | close (20 rows) |
| C56 | TW/_land_* (36) | no (gone 12-05) | - | landings on main; OC; P6 `S01/S02` | close |
| C57 | SUB 74 agent worktrees | no (gone 12-05) | - | OC; P3-6 `g14`; P4-8 | close |
| C58 | API 38 worktrees (11-26..12-03) | yes | in D1 | OC; P3-6 `g14`; P5 sweep | delete (with D1) |
| C59 | TW/ch14diag-land, -land2, fixcheck_33f21ea, leads-tidy, w3_binding_design | no (gone 12-05) | - | OC; P3-11; P6 `S02` | close |
| C60 | 3 ignored files in main `docs/drafts/item4_v1`, `item7_v1` | yes | 25K | P3-4 `g10`; OC | ask (land as .txt or record) |
| C61 | TW/s97a..s99d, s98c etc.; s98t | s98t only | 66M | P4-1..P4-3, P4-9; P6 `F_s98c`, `S02` (s98t) | ask (s98t; rest gone) |
| C65 | tmp_item4c, s85_combined, s74p_lanes, s12m_lanes, SUB/...; API s78d, s80d | API two only | in D1 | P3-1 `g02`; P4-4; OC; P6 | close (gone) + delete API two |
| C66 | /mnt/scratch/dsk_* | no (gone 12-05) | - | OC (`.env`/keys not copied) | close |
| C67 | TW/run4-prep/data | no (gone 12-05) | - | OC; P6 `S02` | close |
| C68 | `~/cluster_controller`, `cluster_shared`, `plots`, `daily3_analysis`, `logs` | yes | 46M, 9.3M, 25M, 3.3M, 35M | OC | ask (keep or retire) |
| C69 | `~/latest_working_backup.tar.gz`, `~/prng_COMPLETE_backup_20251130_071404.tar.gz` | yes | 26G, 465M | P3-14/15 `asis/g28_*`: VM101, Zeus, SER8; sha256 OK 12-04 | delete (VM101 originals) |
| C70 | /mnt/scratch fill | yes | 100G used, 269G free (28 %) | - | close (was 96 %) |
| C71 | main repo `git bundle --all` | yes | 2.3G pack | P3-16 | keep (remake per landing) |
| C72 | 12 owner files `logs/e2e_session/` | yes | small | P3-17; OC | keep |
| C73 | TW/s100b | no (gone 12-05) | - | P4-11 | close |
| C74 | TW/s96b/audit_pass2_work | no (gone 12-05) | - | P4-5; P6 `S02` | close |
| C75 | /mnt/scratch s70p, s60p, s64f, s62p, s67f lanes, alpha_wf, s62f | no (gone 12-05) | - | P5-1..P5-8; P6 `F_s60p`, `F_s70p` | close |
| C76 | `~/.local/state/api-agents/runs` + ledgers | yes | 18M | live; P5-10 | keep; row can close |
| C77 | `~/.claude/projects/<TFM>/` memory, transcripts | yes | live | P5-11, P5-12 | keep; row can close |
| C78 | `~/pass3_*.nohup.out`, `~/pass4_*.nohup.out`, `~/tfm_state_backup.status` | yes | 84K | P5-14 | keep; row can close |
| C79 | TW/s100b2 | no (gone 12-05) | - | P4 `R_records_s99v3_s100b2` | close |
| §3 :561 | `~/dashboard_work` | yes | 3.1M | OC | keep (placement open) |

### B. Staging links and clones named for this task

| Row | Path | Exists | Size | Content lives now | Rec |
|---|---|---|---|---|---|
| B46 | TW/land2stage -> land2/stage (link) | yes | 0 | see TW/land2 (E) | delete link only |
| B46 | TW/land3stage -> TW/next_land_claudemd (link) | yes | 0 | see next line | delete link only |
| B46 | TW/next_land_claudemd | yes | 77M | main (5/5 on main; 0 ignored) | delete |
| B46 | TW/land4stage | yes | 98M | main 3/3; 518 ignored outputs NO COPY | ask |
| B46 | TW/land5stage -> API/...-todoG (link) | yes | 0 | todoG: main 8/9 (TODO later on main) | delete link; todoG in D4 |
| B46 | TW/land7stage -> API/...-todoI (link) | yes | 0 | todoI: main 2/2 | delete link; todoI in D2 |
| B46 | TW/r22r3stage | yes | 78M | main d6b2e54 (20/20); 1 ignored relay log NO COPY | ask |
| B46 | TW/r22v_reuse | yes | 77M | main 8/12; 4 differ; SB (diff) | ask |
| B46 | TW/r22v_ch14c | yes | 136M | main 8/7417 (data/ ch14_land); SB partial; ignored NO COPY | ask |
| B46 | /tmp/gemtrial_base | no | - | - | close |
| B46 | /tmp/lead_read | no | - | - | close |
| B46 | ~/tfm_inbox/gtrial_g1_out | yes | 63M | NO COPY | ask |
| B46 | ~/tfm_inbox/lead_s135a_verify | yes | 28K | NO COPY | ask |

### C. TW branch worktrees (C13, C14; kept by owner 08:08)

| Row | Path | Exists | Size | Content lives now | Rec |
|---|---|---|---|---|---|
| C14 | TW/ch14-learn | yes | 2.7G | branch: P3-16 bundle; data: OC + P6 `S02` | ask |
| C14 | TW/e2e-map | yes | 1.8G | bundle; OC; P6 `F_tfm_worktrees__e2e-map` | ask |
| C14 | TW/e2e-grader, e2e-vote | yes | 948M, 387M | bundle; OC; P3-3; P6 `S02` | ask |
| C14 | TW/selfplay-nn, practice-streams, pwc-offset, step2-repair | yes | 647M, 155M, 144M, 91M | bundle; OC; P6 `S02` or OC only | ask |
| C14 | TW/ch14-diag, pm-record, anchor-brief2 | yes | 49M, 46M, 62M | bundle; OC; P6 `S02` (anchor) | ask |

### D. API worktrees (`~/.local/state/api-agents/worktrees`, 181 folders, 26G, on `/`)

| Row | Path | Exists | Size | Content lives now | Rec |
|---|---|---|---|---|---|
| C58, C65 | D1: 98 folders dated 2026-11-25..12-04, no file changed after 12-05 02:00 (incl. 4 "died" 12-02) | yes | 16.0G | main + OC + P3-6 `g14` + P5 sweep (not re-hashed today) | delete (re-run s102c hash check first) |
| B46 | D2: 19 finished, every change on main, no ignored output (s110b, s111a, s113b, s114b, s116b, s116c, s118a, s119a, s126c, s128a, s131a, todoA-D, todoC1, todoC2, todoF, todoI) | yes | 1.35G | main; run records in API runs (C76) | delete |
| B46 | D3: s119c, s122b (changes on main; 13 and 10 ignored outputs) | yes | 156M | main; ignored NO COPY | ask |
| B46 | D4: 45 folders 12-06..12-08 with files not on main (s110a..s138a, todoE/G/H, s129a, s134a; s139a, s139b, todoJ just finished) | yes | 5.6G | SB (diff + small untracked, until ~12-14); ignored NO COPY | ask (pass 7, then delete) |
| B46 | D5: 11 non-git trial folders (g1-g3, g1r-g3r, gprobe, g1v-g3v, g1w; s134a_lanes; s128a_logs) | yes | 1.66G | NO COPY | ask |
| B46 | API/20261207-162927-s134b | yes | 80M | SB; main 0/26 | KEEP (needed for Step 1 land) |
| B46 | API/20261207-171502-s135a | yes | 79M | SB; main 0/16 | KEEP (needed for Step 1 land) |
| - | API/20261208-074226-s139c (this task) | yes | 78M | running | keep |

### E. TW agent folders made 2026-12-05..12-07 (scratch disk)

| Row | Path | Exists | Size | Content lives now | Rec |
|---|---|---|---|---|---|
| B46 | TW git clones s103b, s103g, s103i, s103m, s104a, s104p, s105a, s106a, s106x, s109a-c, s109e, s109f, s109h, s109k, s109m, s109n, s109p, s109r-t, s109w-z (26) | yes | 41.8G (s104a 12G, s105a 5.9G, s109e 5.8G, s109a 4.6G, s106a 4.1G, s109p 3.2G, s109n 2.4G, s109f 2.2G) | main partly (e.g. s109t 157/165); SB diff (until ~12-12); ignored outputs NO COPY | ask (pass 7, then delete) |
| B46 | TW non-git s106p, s107d, s108d, s109d, s109g, s109i, s109j, s109l, s109u, s109u_enc, s109u_p4, s109v, s110a, s111a, s112d, s113b, s119b, s125a, s126a, s127a, s129a, b39land, _b39_*, _land1, land1r2, land2, _land2_paths.txt, w2fix, todo_b109 (31) | yes | 36.8G (s109u 29G, s109j 4.6G, s129a 1.4G, s113b 1.1G) | NO COPY (after pass 6; SB skips non-git) | ask (pass 7, then delete) |
| B46 | TW/*.launch.log (13) | yes | 52K | NO COPY | ask |
| B46 | TW/s99f | yes | 10G | P4-2 (to 12-05 00:40); later files NO COPY | ask (owner 08:04: pending) |
| B46 | TW/s101x | yes | 1.4G | NO COPY | ask (pending, item 7) |
| B46 | TW/s102c, s100b4 | yes | 2.5G, 520K | pass 6 scripts in `pass6_20261205/scripts`; rest NO COPY | keep (record of the 12-05 removals) |
| B46 | TW/_read | yes | 64M | P3-10, P4-14; later NO COPY | keep (backup logs) |
| C61 | TW/s98t | yes | 66M | P6 `S02` (SAFE); no change after 12-05 | ask (owner kept 08:08) |

### F. Home-folder run and scratch copies named by TFM rows

| Row | Path | Exists | Size | Content lives now | Rec |
|---|---|---|---|---|---|
| B57 | `~/run06r2c_20261206` (+ `_staging`, launch/p*.sh/.out) | yes | 274M + 1.2M | NO COPY | KEEP (Step 5 rerun input) |
| B57 | `~/run06r1_20261205`, `~/run06r1b_20261205`, `~/run06r2_20261206`, `~/run06r2b_20261206` | yes | 78M, 354M, 78M, 79M | NO COPY (ignored outputs; run logs cited by B57) | ask |
| B57 | `~/run06r{1,1b,2,2b}_staging_*`, `run06r*_launch_*.sh`, `run06r2*_p*.sh`, `run2_probe*` | yes | 4.8M | NO COPY | keep (launch record) |
| B46 | `~/run06_deploy_b7f2a8c`, `~/run4_deploy_0e13dd6` | yes | 296K, 704K | OC / P5 sweep (before 12-05) | keep (small, cited) |
| C20 | `~/run4_attempt{1,2,3}_*`, `~/run4_confirm1_fault_*`, `~/run{CDE,FGH,I..Q,M2,O2}_evidence_*` | yes | 1.3G | OC; no change after 12-05 | keep (cited by LEADS) |
| B46 | `~/s113a_scratch`, `s114a`, `s114b`, `s115a`, `s119a`, `s122a`, `~/r22_s111b_scratch` | yes | 1.3G, 435M, 235M, 1.3G, 241M, 496K, 188K | NO COPY | ask (pass 7, then delete) |
| B46 | `~/tfm_beta_scratch` | yes | 28K | OC (2026-11-21) | ask |

## Totals

Rows that would close on the owner's yes: **54 of 70**.
- Already gone (removed 2026-12-05, content copied): C17, C22, C27, C28, C30, C31, C33-C55 (23), C56, C57, C59,
  C66, C67, C73, C74, C75, C79 = 38.
- Close with a delete here: A23, A25, B53, B54, C58, C65, C69 = 7.
- Close as recorded or keep-in-place: B46, B56, C20, C24, C26, C70, C76, C77, C78 = 9.
- Stay open (16): A20, B102, C13, C14, C18, C19, C21, C23, C29, C32, C60, C61, C68, C71, C72, §3 :561.

GB freed by the "delete" lines: **about 43.8 GB**.
- D1 API old 16.0 G + D2 API on main 1.35 G + next_land_claudemd 0.08 G + C69 archives 26.4 G.
- 16.0 + 1.35 + 0.08 + 26.4 = 43.8 GB, all on `/` (63 % full). Links: 0.
- Git objects (A23, A25, B53, B54): freed only at the next `git gc` after reflog expiry; not counted.
- If "ask: pass 7, then delete" is approved as well: about 90 GB more (E 41.8 + 36.8, D4 5.6, D5 1.7,
  home scratch 3.4, run06 0.6, r22 0.4).

Folders with NO COPY (never recommended for delete here):
- API D3 (2), D4 (45), D5 (11); s134b, s135a (KEEP).
- TW: 26 git clones of E (ignored outputs; diffs only in SB), 31 non-git entries of E, 13 launch logs,
  s99f and _read (files after their pass), s101x, s102c, s100b4 (besides pass 6 scripts), _briefs (new files),
  land4stage, r22r3stage (1 file), r22v_reuse, r22v_ch14c.
- Home: `~/run06r2c_20261206` (KEEP), `~/run06r1_20261205`, `~/run06r1b_20261205`, `~/run06r2_20261206`,
  `~/run06r2b_20261206`, their staging folders and launch scripts, `~/s113a_scratch`, `~/s114a_scratch`,
  `~/s114b_scratch`, `~/s115a_scratch`, `~/s119a_scratch`, `~/s122a_scratch`, `~/r22_s111b_scratch`.
- `~/tfm_inbox/gtrial_g1_out`, `~/tfm_inbox/lead_s135a_verify`.
- Files after 2026-12-05 in `~/tfm_loop_selftest`, `~/tfm_test_fixtures` (C23).
