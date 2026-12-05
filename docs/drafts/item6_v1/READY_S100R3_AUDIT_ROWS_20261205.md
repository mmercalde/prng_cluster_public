# Rows for the final check's 15 new gaps (V1-V15), and backup pass 5 stub (task s100r3-audit-rows-v4)

Documents only. Written in `TW/s99d` (`/mnt/scratch/tfm_worktrees/s99d`, = `~/tfm_worktrees/s99d`). No git write, no commit, no push,
no relay, no GPU, no pipeline. Nothing deleted. No draw value, data file or key-pattern file opened. Earlier edits in s99d kept (the
`git diff --stat` before and after shows the same three tracked files). No sub-agent was used: the edit is one file region per document,
and the two checks ran side by side in one shell (below).
Paths: `SUB/` = `/mnt/scratch/tfm_worktrees/sub/`, `API/` = `~/.local/state/api-agents/worktrees/`, `TW/` = `/mnt/scratch/tfm_worktrees/`.

## Prior record

| Search run | Found | Label |
|---|---|---|
| `sha256sum docs/TODO_CONSOLIDATED.md docs/BACKUP_RECORD_20261204.md` at start | TODO `239097e36d1ab8bf…` (= s100r2's and the final check's hash); BACKUP_RECORD `56756a73bba189e7…` (= the final check's "now" hash) | ALREADY RECORDED (the source's line numbers hold) |
| Read `TW/s99v4/SIGNOFF_AUDIT_V4_20261205.md` :1-31 (verdict, prior record), :150-270 (§4-§9) | the source: §5 gap table V1-V15, §7 proposed row text | input |
| `grep -nE '^\| *(C16\|C18\|C19\|C20\|C26\|C74\|B46\|A20) '` TODO; `grep -n '^#'` TODO and BACKUP_RECORD | rows to extend (C16 :231, C18 :233 at start); last row C74 :289; BACKUP_RECORD has §1-§8, no §9 | ALREADY RECORDED |
| The final check's own `grep` for C75 (`out/row_check.txt`, its prior record) | no C75 | NEW rows C75-C79 |
| `grep -rlE 's99v4\|pass 5\|Pass 5\|\bC7[5-9]\b'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/item6_v1/` | 2 files: `docs/exchange/to_beta/X-RANDOM-SCREEN_R2_ALPHA_CLOSING_NOTE.md:38-44` and `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md:697-815`, both about "fix pass 5" of the random-screen review; read: not about backups | not related |
| The final check's prior-record labels (its :17-27) | V1-V8, V10, V11, V12, V14, V15 NEW; V9 ALREADY RECORDED as not backed up (C18, BACKUP_RECORD §4 :49); V13 ALREADY RECORDED as a row (C16) | taken as given; V9 and V13 extend their rows; the others get new rows |
| `awk` over `TW/s99v4/out/gaps_files.tsv` (count and byte sum per gap) | per-gap counts and bytes equal §5's for V1-V7, V9-V12, V14. V13: 36 lines, 251,181 B; §5 says 37 / 251,287: `~/agy_trial/keys/t2_plant.diff` (106 B, `ls -la`) is not in the list. V8 and V15 have no lines | NEW (a list gap; written into the C16 note and §9) |
| `sha256sum TW/s100b2/backup_pass4_20261205.sh pass4_lib.py` | `1874405d059aea24…`, `37e2b229e850060c…` (= §7's text) | ALREADY RECORDED |

Changes no ruling. Not searched: GitHub, the Zeus host, SER8, `.127`, the rigs, the private repository, project documents outside the
repository, the owner's chat. The final check's facts (counts, "no copy") were not re-measured, except the per-gap sums of `gaps_files.tsv`
and the two script hashes above.

## 1. Gap → row → line

Lines are `docs/TODO_CONSOLIDATED.md` after this edit (sha256 below), and `docs/BACKUP_RECORD_20261204.md` §9 (P5 item).

| Gap | Row | TODO line | Pass-5 item (BACKUP_RECORD line) | Copy wording |
|---|---|---|---|---|
| V1 `s70p_lanes` | C75 (new) | 292 | P5-1 (158) | backup pass 5 (2026-12-05), see `docs/BACKUP_RECORD_20261204.md` section 9 |
| V2 `s60p_proof` | C75 | 292 | P5-2 (159) | same |
| V3 `s64f_lanes` | C75 | 292 | P5-3 (160) | same |
| V4 `s62p_proof/lanes` | C75 | 292 | P5-4 (161) | same |
| V5 `s67f_lanes` | C75 | 292 | P5-5 (162) | same |
| V6 `alpha_wf/{A,B}` | C75 | 292 | P5-6 (163) | same |
| V7 `s62f_fixup/clean_tree` | C75 | 292 | P5-7 (164) | same |
| V8 3 git blobs | C75 | 292 | P5-8 (165) | same |
| V9 screen trial 1 folders | C18 (dated note) | 235 | P5-9 (166) | same |
| V10 API agent `runs/` and ledgers | C76 (new) | 293 | P5-10 (167) | same |
| V11 `~/.claude/projects/*/memory` | C77 (new) | 294 | P5-11 (168) | same |
| V12 TFM session transcripts | C77 | 294 | P5-12 (169) | same |
| V13 key-pattern files | C16 (dated note) | 233 | P5-13 (170) | "Not copied: may hold credentials; owner decides (paths listed in `TW/s99v4/out/gaps_files.tsv`…)", plus the note that the list leaves out `~/agy_trial/keys/t2_plant.diff` |
| V14 pass 3/4 nohup output, state-backup status | C78 (new) | 295 | P5-14 (171) | backup pass 5 … section 9 |
| V15 `TW/s100b2` | C79 (new) | 296 | P5-15 (172) | row only; copy already in pass 4 (`R_records_s99v3_s100b2.tar.zst`, 53/53 the same, final check §5) |

Also: a dated paragraph "Section 0b updated 2026-12-05 (second)" at TODO line 31, the same form as s100r2's at :29.
Choices against §7: V11 and V12 got a new row C77 (§7 offered "C19 note or new row C77"); V14 got a new row C78 (§7: "BACKUP_RECORD note,
or new row C78"), so that both have a row the guard and the landing check can see.
Not done, as out of scope (the task's "Not counted is NOT in scope"): §7's "Owner decisions to record" (a C20 note for `~/testu01_install`,
a line for the home personal/tool groups and `/opt/cluster_notify`). They are named only in BACKUP_RECORD §9 "Not in scope" (line 174), as
decisions left to the owner.

## 2. BACKUP_RECORD §9

`docs/BACKUP_RECORD_20261204.md` :142-178 (new): heading "9. Pass 5 (2026-12-05): the 15 new gaps of the final check"; why (the final
check swept all of `/mnt/scratch` and the home folder, outside every root checked before); stub rule (until the last four columns are
filled, the item is NOT copied); table P5-1 … P5-15 with columns Item, Gap, Row, What, Source, Files, Bytes, Archive name, sha256, Locations,
Checked, the last four `pending`; paragraph "Not in scope" naming the final check's "Not counted" groups (personal, third-party and tool
files, 305.0 GB in sweep E, nested third-party clones, `/opt/cluster_notify`) and pass 4's two skipped `~/Downloads` groups
(`N17_testu01`, `X_downloads_other`), as decisions left to the owner. P5-13 says "Not copied: may hold credentials; owner decides" in
its What cell, so a pass run must skip it unless the owner says otherwise. P5-15 says it is already copied (pass 4) and listed for the record.

## 3. Check outputs (run in s99d, 2026-12-05, side by side; `GIT_OPTIONAL_LOCKS=0`, `python3 -B`)

`python3 -B scripts/todo_landing_check.py` (saved `_tools_s100r3/landing_check.txt`, sha256 `95595957fdc1c4f7…`):

```
todo landing check: pass against base HEAD
exit 0
```

`python3 -B _tools_s99d/run_c7.py` (saved `_tools_s100r3/c7_run.txt`, sha256 `8a4d42c87bfb4f6c…`):

```
wall 41.0
{"main_commits": 1060, "main_blobs": 6139, "t_main": 4.0, "refs_not_on_main": 13, "repos": 406, "t_walk": 6.6, "t_repos": 18.0, "t_loose": 28.7, "items_total": 310, "items_named": 307, "t_total": 41.0}
C7 loose /home/michael/.local/state/api-agents/worktrees: 171 file(s) in 1 folder(s), in no repository, never on main: 20261202-165612-s62f_prooffixup.done, 20261202-165612-s62f_prooffixup.prompt.txt, 20261202-165612-s62f_prooffixup.result.json ...
C7 loose /mnt/scratch/tfm_worktrees: 14 file(s) in 1 folder(s), in no repository, never on main: land-step23-final.paths, s100b.launch.log, s100b2.launch.log ...
C7 loose /mnt/scratch/tfm_worktrees/sub: 505 file(s) in 1 folder(s), in no repository, never on main: 20261128-061336-s3t-attack3.done, 20261128-061336-s3t-attack3.prompt.txt, 20261128-061336-s3t-attack3.result.json ...
exit 0
```

Against the final check's run (§4: 312 total, 307 named, 5 unnamed): `TW/s100b2` (V15) and `TW/s99v4` are now named (C79; the
`TW/s99v4/…` paths in C75-C79). The three still unnamed are the root tops: API top (C26 names it; the guard cannot name a root's own
files), `TW/` top and `SUB/` top, the same three as s100r2's run. `TW/` top now holds 14 loose files, not 12. The newest is
`s99v4.launch.log` (Dec 5 01:00, `ls -la`). The 14th was not identified by name (UNVERIFIED). The loose top-level launch logs are row
C28's / P4-14's kind, and later ones have no copy until a later pass.

## 4. Files changed

| File | Change | sha256 after |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md` | :31 new update paragraph; :233 C16 note (V13); :235 C18 note (V9); :292-296 new rows C75-C79 | `aecdffc18e67a7177a8632ed814ba74e273a03d64e9a77b45fed714854047d14` |
| `docs/BACKUP_RECORD_20261204.md` (untracked) | :142-178 new §9 | `b557b7d60eeefe193372f1105552ad7d1d595a4f8c10c60c665547a51300707d` |
| `_tools_s100r3/landing_check.txt` (new) | landing check output | `95595957fdc1c4f753f6e015b8eb4de5df9966cab3dc925b854c4be61a77be54` |
| `_tools_s100r3/c7_run.txt` (new) | guard output | `8a4d42c87bfb4f6c1f80becbd128effae15a9412d58e77ef00dfedc4a9baf825` |
| `docs/drafts/item6_v1/READY_S100R3_AUDIT_ROWS_20261205.md` (new) | this report | (not self-hashed) |

`AGENTS.md`, `CLAUDE.md` and the other untracked s99d files were not touched (earlier edits kept).

## 5. For the lead

- Backup pass 5 must still be run and §9's last four columns filled; until then V1-V12 and V14 have no copy.
- The pass-5 script needs a source list that adds `~/agy_trial/keys/t2_plant.diff` if the owner says to copy V13. `gaps_files.tsv`
  does not list it.
- V12 (974.6 MB) and V10 are live; the pass counts them again at run time.
