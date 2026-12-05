# READY: re-check s99v3 rows in section 0b and backup pass 4 stub (task s100r2-audit-rows-v3, 2026-12-05)

Documents only. Written in `TW/s99d` (= `/home/michael/tfm_worktrees/s99d` -> `/mnt/scratch/tfm_worktrees/s99d`). No commit, no push, no
relay, no GPU, no pipeline. Nothing deleted. No draw value opened or printed. No sub-agent was used: the work was two file edits and two
checks, and the two checks ran side by side. Every existing edit in s99d is kept (s100r's rows, the lead's filled section 7 of
`docs/BACKUP_RECORD_20261204.md`): my changes only add text (one row cell grows per note; two rows and two paragraphs are new).

## Prior record

| Search run (in s99d) | Found | Label |
|---|---|---|
| `grep -rlniE 'pass 4\|backup_pass4\|s99v3\|TestU01'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (incl. `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md` (HEAD and working copy), `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/item6_v1/`, `docs/BACKUP_RECORD_20261204.md` | "pass 4" hits are all other things (fix pass 4 of s92h/s95g, `TB_RULING_REQUEST_IPC_SERIALIZATION_S150.md:163` "Reverse hybrid (Pass 4)", Beta review X-RANDOM-SCREEN R2 :23). No backup pass 4 anywhere. `TestU01`: `AUDIT_PASS2_FILES_20261204.md:116`, `:446` (the package listed as a third-party download, "Not proposed") | backup pass 4: **NEW**. TestU01 package: ALREADY RECORDED as a folder; the three daily3 files in it with no copy: NEW (N17, cited in the C20 note) |
| `grep -nE '^\| *<id> '` TODO for the rows the re-check names (A11, A20, C15, C18, C20, C22, C23, C24, C28, C32, C33, C55, C57, C61, C63, C65) and for C73/C74 | each named row once, at the line the re-check gives (sha256 of TODO before my edit `66ecf206…`, the re-check's file); highest C id C72, no C73/C74 | ALREADY RECORDED (rows); C73, C74 NEW |
| `grep -n s96b` TODO | only C18:231 (in passing) | N5 folder NEW as a row (C74) |
| The re-check `TW/s99v3/SIGNOFF_AUDIT_V3_20261204.md` sections 1, 2, 5-8; `out/nocopy_by_folder_final.tsv` (spot check: s97a 8,429 + 15,324 = 23,753; s96b 2 / 36,898,720; w2gate 746 + 325 = 1,071; `_scratch_s90dx` 38 / 5,869,931; s37x 62 / 3,375,581; s100b 10 / 116,359; s99v 23 / 14,134,258; `_read` 2 / 13,373; `_briefs` 1 / 5,546) | the 17 gaps and the proposed text; the figures agree with its data | input; N1-N17 NEW per the re-check's own prior record |

CHANGES A RULING: none by this task. The re-check's own CHANGES A RULING (gap 2's 135 folders, s100b "the owner decides") is carried in
the C65 note and P4-4; whether those 153.7 MB are copied stays the owner's call through pass 4.
Not searched: GitHub, the Zeus host, SER8, the private repository, project files outside the repository, the owner's chat. Figures not
re-measured by me beyond the spot check above: they are the re-check's (2026-12-04 23:30-23:58).

## 1. Gap -> row -> line (`docs/TODO_CONSOLIDATED.md`, sha256 `239097e3…a36a72`)

Every note ends with "copy: backup pass 4 (2026-12-05), see `docs/BACKUP_RECORD_20261204.md` section 8" (C20 asks the owner first).

| Gap | What | Row | Line | Pass-4 item |
|---|---|---|---|---|
| N1 | `TW/s97a/.proof` 23,753 / 490.3 MB | C61 (note) | 276 | P4-1 |
| N2 | `TW/s99f` 22,808 / 396.4 MB + 41 git objects | C61 (note) | 276 | P4-2 |
| N3 | `TW/s99d` 38 / 825.2 MB | C61 (note) | 276 | P4-3 |
| N4 | gap 2's other folders 7,553 / 153.7 MB | C65 (note) | 280 | P4-4 |
| N5 | `TW/s96b/audit_pass2_work` 2 / 36.9 MB | **C74 (new row)** | 289 | P4-5 |
| N6 | `SUB/w2gate_runs` 1,071 / 19.1 MB | C55 (note) | 270 | P4-6 |
| N7 | `TW/_scratch_s90dx` 38 / 5.9 MB | C33 (note) | 248 | P4-7 |
| N8 | s37x `logs/s37x` 62 / 3.4 MB | C57 (note) | 272 | P4-8 |
| N9 | `TW/s97x/attack_item7` outside `tree_*` 73 / 1.4 MB | C61 (note) | 276 | P4-9 |
| N10 | `TW/s99v` 23 / 14.1 MB (and `TW/s99v3`) | C61 (note) | 276 | P4-10, P4-19 |
| N11 | `TW/s100b` 10 / 116 KB | **C73 (new row)** | 288 | P4-11 |
| N12 | 235 guard-rule files / 4.2 MB in 27 folders | C24 (note) | 239 | P4-12 |
| N13 | 62 nested-repo git objects / 43 KB | C63 (note), A20 (note) | 278, 142 | P4-13 |
| N14 | `TW/_read/lead`, `TW/_briefs`, `TW/` top logs | C22, C32, C28 (notes) | 237, 247, 243 | P4-14 |
| N15 | switch_check runs 24 files + 120 objects | C23 (note) | 238 | P4-15 |
| N16 | `~/tfm_loop_selftest` 996 / 25.6 MB | C23 (note) | 238 | P4-16 |
| N17 | 3 daily3 files in `~/Downloads/TestU01` | C20 (note) | 235 | P4-17 |
| section 2 | OWNER_RULING file changed at 22:53 | C18 (note) | 233 | P4-18 |
| goal 4 | the guard's rule must widen | C15 (note) | 230 | none |

Also new: the paragraph "**Section 0b updated 2026-12-05** (task s100r2)" at line 29, after s100r's paragraph, naming the source, the
new rows and the noted rows.

## 2. Notes applied (re-check section 2 and weak spots)

- **CHANGED file** (section 2): C18:233 records that `OWNER_RULING_s90_landing_20261204.txt` changed again at 22:53:52 (9,212 B, sha256
  `0260af74592ba339…`), that pass 3 holds the 22:43 bytes (`63355ad456c36ed4…`), and that the newest bytes are in no copy -> P4-18.
- **Weak spot A11** (section 1): A11:133 now records that `refs/remotes/public/claude/project-status-review-r222oc` = `2d3e5ce` is in the
  pass-3 bundle (`TW/s99v3/out/bundle_heads.txt`), so the tip has a copy off the ref; GitHub still UNVERIFIED. No pass-4 item needed.
- **Weak spot C63** (section 1): C63:278 records that `registry-repair`'s files have copies but 46 objects of its nested fixture repos have
  none (folded into the N13 note).
- **C15 guard** (goal 4): C15:230 records that the rule counts git-ignored files only under `docs/` and `tests/` and does not look inside
  nested git repositories; it must count git-ignored files outside `docs/` and `tests/` (caches excepted, as the re-check counted them) and
  check the objects of every nested repository. Next step written: widen the rule in TW/s98a before it lands; the attack agent tests it.

## 3. `docs/BACKUP_RECORD_20261204.md` section 8 (sha256 `f501b17b…5544c`, lines 104-138)

"Pass 4 (2026-12-05): the 17 new gaps of the re-check": why (quoting the re-check: "both used the C15 guard rule (git-ignored files count
only under `docs/` and `tests/`)"), the not-copied-until-filled warning, and a table with columns Item, Gap, Row, What, Source, Files,
Bytes, Archive name, sha256, Locations, Checked; 19 items P4-1 to P4-19 (N1-N17, the CHANGED file, the re-check folder itself); the last
four columns are `pending` for the lead. Section 7 is untouched (I appended only; the file's last line before my text was section 7's
last table row).

Points for the lead: P4-3 (s99d) now also holds `_tools_s100r2/` and this report; P4-17 is copy-or-retire at the owner's word (the files
are derived from daily3 data); P4-19 has no count (the re-check gave none for its own folder; `/tmp/s99v3`, 2.5 GB bundle clone, is
named as not part of it).

## 4. Check outputs (run in s99d, 2026-12-05, on the final files)

`python3 -B scripts/todo_landing_check.py`:

```
todo landing check: pass against base HEAD
exit 0
```

`python3 -B _tools_s99d/run_c7.py` (exit 0):

```
wall 35.5
{"main_commits": 1060, "main_blobs": 6139, "t_main": 4.9, "refs_not_on_main": 13, "repos": 406, "t_walk": 6.5, "t_repos": 20.3, "t_loose": 34.8, "items_total": 310, "items_named": 307, "t_total": 35.5}
C7 loose /home/michael/.local/state/api-agents/worktrees: 171 file(s) in 1 folder(s), in no repository, never on main: 20261202-165612-s62f_prooffixup.done, … (API top; C26 names it)
C7 loose /mnt/scratch/tfm_worktrees: 11 file(s) in 1 folder(s), in no repository, never on main: land-step23-final.paths, s100b.launch.log, s100b2.launch.log ...
C7 loose /mnt/scratch/tfm_worktrees/sub: 505 file(s) in 1 folder(s), in no repository, never on main: 20261128-061336-s3t-attack3.done, …
```

Compared with the re-check's run (312 total, 307 named, 5 unnamed): `TW/s100b` is now named (row C73) and `TW/s99v3` is now named (C61
note); 310 items in total now (2 fewer than at 23:45; why the total dropped I did not check, UNVERIFIED — the folders are live). The 3 left
unnamed are the three root sets' own loose files, which the guard cannot name (re-check section 5). The `TW/` top now holds 11 loose
files (9 at 23:45), e.g. `s100b2.launch.log`: live, made after the re-check; P4-14 should count the `TW/` top again at run time.

## 5. Files changed

| File | Change | sha256 now |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md` | 16 row notes, rows C73 and C74, the 2026-12-05 paragraph (was `66ecf206…`) | `239097e36d1ab8bf66a02623610052c3a5295bb95e1184374853f0bc55a36a72` |
| `docs/BACKUP_RECORD_20261204.md` | section 8 appended (was `625bffed…`) | `f501b17b313856681b78a98ff3eaa94ced9a38cb7948ed8e3b20d6c9ee35544c` |
| `_tools_s100r2/apply_rows.py` | new: the script that made the notes and rows (the C20 sentence citing `AUDIT_PASS2_FILES:116/:446` was added after it by a one-off inline replace, not in this script) | `867fc44e6d8c1a8c84730e7b33cfbb74f0b9264e3d4c8b5dd12a5c4e8b806d0c` |
| `docs/drafts/item6_v1/READY_S100R2_AUDIT_ROWS_20261205.md` | new: this report | (not self-hashed) |

Outside s99d: `/tmp/s100r2_landing.txt`, `/tmp/s100r2_c7.txt` (check outputs, quoted above). No job is left running.
