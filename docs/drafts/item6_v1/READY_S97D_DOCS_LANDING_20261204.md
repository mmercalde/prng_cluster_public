# READY — s97d documents landing, 2026-12-04 evening

Team Alpha documentation agent, task s97d. Worktree `/home/michael/tfm_worktrees/s97d` (= `/mnt/scratch/tfm_worktrees/s97d`),
a clone of main at `56c5ee7`. **Documents only: no code file changed.** Nothing was committed or pushed. No relay was run.
No GPU or pipeline was used. Nothing was deleted. No real draw value is printed here or in the copied evidence. The two
evidence files hold trial settings, row indices and counts only.

## Prior record

**1. Searches run** (from the worktree root, at `56c5ee7` plus this task's edits).
Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`

- `grep -rln -- "<p>" $S` for each p in: `S149-CKPT\|S149\] Per-trial`, `PublicationError`, `compatibility symlink`,
  `field_mappings.json`, `optuna_studies`, `selfplay engine\|RANGE-MINER as .*selfplay\|range miner as self`,
  `PRNG_FLUSH_EVERY`, `File hashes are policy`, `X-PWC-CACHE-RESET`, `OVERVIEW_v1_1`.
- `grep -rn "field_mappings\|optuna_studies\|S149-CKPT\|PRNG_FLUSH" docs/drafts/item6_v1/*.md`.
- `grep -rlin "range.miner" docs | xargs grep -li "selfplay\|self-play"`, then
  `grep -n -i "range.miner" docs/TB_UPDATE_SELFPLAY_REFRAMING_2026-07-28.md docs/TODO_SELFPLAY_AND_LLM_AUTONOMY.md`.
- `grep -n "checkpoint\|CKPT" docs/SESSION_CHANGELOG_20260321_S149.md`.
- `grep -rn "PRNG_FLUSH_EVERY" --include=*.py .`.
- Section 0b of `docs/TODO_CONSOLIDATED.md` (rows A1-A23, B1-B38, C1-C24) read in full.

**2. Documents found that already decide, schedule or record the subject**

| Subject | Record |
|---|---|
| Rows worked here | `docs/TODO_CONSOLIDATED.md` section 0b, rows A12, A13, A14, A17, A19, B38 (each row's own Next) |
| S149 per-trial checkpoint | `docs/SESSION_CHANGELOG_20260321_S149.md:58-75` (built), `:134-135`; `docs/SESSION_CHANGELOG_20260322_S152.md` (atomic tmp name). Nothing in S records it against the D3.5 finalizer's symlinks |
| D3.5 finalizer symlink refusal | `utils/run_finalizer.py:1390-1412` (docstring: "NO EXISTING REGULAR FILE MAY BE SILENTLY REPLACED"); `PROJECT_FILE_CATALOG.md`, `CHAPTER_3_ALIGNMENT_AUDIT.md` (hits for `PublicationError`/`compatibility symlink`, design records, not this collision) |
| Missing `schemas/field_mappings.json` | `docs/exchange/to_beta/X-PWC-SHUTDOWN_R1_ALPHA_REVIEW_REQUEST_shutdown_and_stage4_fixes.md:74`, `:131` (A2: copied by hand for PWC trees; "the only git-ignored file under `schemas/`"); `X-STEP1-CREDIT-WAL_R1_BETA_REVIEW.md:154` (non-fatal message) |
| Missing `optuna_studies/` | `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md:135-137` (fresh clone, "unable to open database file"); `PROOF_S90_COMBINED_20261204.md:84` |
| RANGE-MINER and selfplay | `docs/TB_UPDATE_SELFPLAY_REFRAMING_2026-07-28.md:64-70` (attribution arrays only, not an engine); row B37 (U-34). No record of RANGE-MINER as the selfplay engine |
| Selfplay "runs continuously" | `CLAUDE.md:58` (learning loop item 7) |
| Hash policy wording | Row A13; rows B35, B36 (the TODO lines of the same patch); row C9 (the survey the wording names) |
| Relay LEDGER rows | Row A19; the six exchange files on main (`docs/exchange/to_beta/`, `from_beta/`) |
| Loop overview v1.1 | Row A12; `X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md`; row C10 |

**3. Labels for each item this landing raises**

| Item | Label |
|---|---|
| A13 hash wording, A14 maps, A17 records, A19 ledger rows, A12 report | ALREADY RECORDED (rows A12-A19, section 0b) |
| B38 screen trial 1 result | ALREADY RECORDED (row B38, status updated from PREPARED to RUN) |
| Boundary row hash `56c5ee7` | ALREADY RECORDED (discovery-boundary row, section 0) |
| B39 S149 checkpoint against the D3.5 finalizer | NEW (the checkpoint and the finalizer are each recorded; their collision is not) |
| B40 files a fresh worktree lacks | NEW for Step 1 start-up; the schema file is ALREADY RECORDED for PWC trees (X-PWC-SHUTDOWN R1 request `:131`); the `optuna_studies/` failure is ALREADY RECORDED for a test suite (READY_S90D `:135-137`) |
| B41 RANGE-MINER as the selfplay engine; selfplay when TFM is idle | NEW (owner direction). Its "when TFM is idle" differs from `CLAUDE.md:58` ("meant to run continuously"). The owner said at 17:16 that the contract is tentative. Whether `CLAUDE.md:58` changes is **the owner's**; this task did not edit it |
| Runbook corrections | ALREADY RECORDED (the runbook, row B38) |

**4. Not searched:** the Zeus host, ser8 archives, the rigs, `.127`, the private repository and its branches, project
documents outside the repository, `logs/e2e_session/` beyond `OWNER_RULING_s90_landing_20261204.txt`, and the code
history beyond the anchors named here.

---

## 1. What is in this folder for landing

Every file, where it came from, and its sha256. "Row prefix" is the prefix the to-do row cites. Each matches.

### 1a. Plain unchanged copies (new files)

| File | Source | sha256 | Row prefix |
|---|---|---|---|
| `docs/drafts/hash_policy_v1/TODO_AND_POLICY_WORDING_V2_20261202.patch` | `/mnt/scratch/tfm_worktrees/sub/20261202-115727-s53d_todolines2/docs/drafts/hash_policy_v1/` (that folder's HEAD `d6b4235`) | `8e3390b13890b3445f744c7e3ef88f1d758bee7c748e820a71cea452e39979d7` | A13: 8e3390b1 ✓ |
| `docs/drafts/item6_v1/screen_trial1_evidence/arm1_final.txt` | VM101 `/home/michael/tfm_worktrees/_read/s91/arm1_final.txt` (mtime 2026-12-04 16:56) | `2d9d1aaf5cbca8d7035fb829a9aee8d9c5822934bbca97e1f841bb732bdd41df` | none cited (B38 now cites 2d9d1aaf) |
| `docs/drafts/item6_v1/screen_trial1_evidence/arm2_final.txt` | VM101 `/home/michael/tfm_worktrees/_read/s91/arm2_final.txt` (mtime 17:27) | `2c27cdcbc4033a1d6343907c9403728f523f4660e6f3f242ec973c2d5440e066` | none cited (B38 now cites 2c27cdcb) |

None of the three is git-ignored (`git check-ignore -v` printed nothing, exit 1).

### 1b. Files changed in place

| File | Change | sha256 after | Source of the change |
|---|---|---|---|
| `CLAUDE.md` | +1 line, rule 9 "File hashes are policy" (now `CLAUDE.md:148`) | `25b82cd0349503bce6321a99f71f8afc643853e027669e2767289db7d21d5a3e` | A13 patch hunk, applied unchanged |
| `AGENTS.md` | +5 lines, the same policy (now `AGENTS.md:99-103`) | `2fb348fe37ee0f461917f57a5d3524bbea5e1733e1f4fbad625b3e5171972f91` | A13 patch hunk, applied unchanged |
| 21 `TODO_MASTER_*` files (list in section 3) | +2 lines each: the "SUPERSEDED (owner 2026-12-02)" header and a blank line. `git diff --numstat` shows 2/0 for every one | section 3 | A13 patch hunks, applied unchanged |
| `docs/exchange/LEDGER.md` | +3 rows, byte for byte from `/mnt/scratch/tfm_worktrees/rig-gpu-fault/docs/exchange/LEDGER.md:41-43` (that file's sha256 `2512bb2e...`, row A19 prefix 2512bb2e ✓), inserted between the 2026-11-18 04:22 row and the 2026-11-20 05:42 row (now `:41-43`) | `428e4eab161b1ce505512b579b5bf5a561be217b611b3f26e5bc1d32d4d824b9` | A19 |
| `docs/TODO_CONSOLIDATED.md` | Part 2 edits (section 4 below) | `4b2e1988dda18696a4da75d7711f1ce406aa765a45152823aae37fc0a8b71fc0` | this task |
| `docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md` | status line, new section 0a, P04, P06, launch-time note | `cbb6f9a22c76c0fdd9118e036fa6a96fc0c483598fd174244538e7faa81661e4` | this task |
| `docs/drafts/item6_v1/READY_S97D_DOCS_LANDING_20261204.md` | this report (new) | (computed at landing) | this task |

---

## 2. Part 1, row by row

### A13: hash-policy wording and SUPERSEDED headers (prepared; the owner lands it)

- The patch (sha256 `8e3390b1...`, 286 lines) touches 24 files: `AGENTS.md`, `CLAUDE.md`, 21 `TODO_MASTER_*` files and
  `docs/TODO_CONSOLIDATED.md`.
- `git apply --check` on `56c5ee7` fails on one file only: `docs/TODO_CONSOLIDATED.md:6` "patch does not apply". That
  hunk was written against the to-do file of 2026-12-02 (`index 75da7f6`). It adds two "Section 0 updated" paragraphs
  and 17 rows. Rows B35 and B36 already record those 17 rows as "drafted in the s53d patch", to be checked against
  `aa29a31` and `2b71e40` before they are added one row each. **So that hunk was not applied.** All other hunks were
  applied unchanged with `git apply --exclude=docs/TODO_CONSOLIDATED.md`.
- The diff the owner lands:

```diff
--- a/AGENTS.md
+++ b/AGENTS.md
@@ -96,6 +96,11 @@ Full text: `docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md`.
   architecture, scope, build order or acceptance criteria also gets a line in a tracked document
   that names the ruling file (owner 2026-11-29; `docs/exchange/sync/`). The architecture
   reference is `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md` (owner 2026-11-28).
+- **File hashes are policy.** Every step records the sha256 of each file it reads as input and each
+  file it writes as output, in that step's own record. A step that checks whether a file is "the
+  right one" checks by hash, never by name, size or date. Reason (owner, 2026-12-02): an automated
+  learning code must be able to trace its files. Existing gaps are listed in the hash survey of
+  2026-12-02 and are closed a few lines at a time, not by a rewrite.
 
 **What you review, and when**
--- a/CLAUDE.md
+++ b/CLAUDE.md
@@ -145,6 +145,7 @@
 8. Every session: write the end-of-session handoff (...) Raw logs stay ignored (owner 2026-11-29; `docs/exchange/sync/`).
+9. **File hashes are policy.** Every step records the sha256 of each file it reads as input and each file it writes as output, in that step's own record. A step that checks whether a file is "the right one" checks by hash, never by name, size or date. Reason (owner, 2026-12-02): an automated learning code must be able to trace its files. Existing gaps are listed in the hash survey of 2026-12-02 and are closed a few lines at a time, not by a rewrite.
 
 ## 2. Environment
```

  Each of the 21 `TODO_MASTER_*` files gets, as its first line:
  `> SUPERSEDED (owner 2026-12-02): the current to-do list is docs/TODO_CONSOLIDATED.md. This file is kept as history; its checkboxes are not a status.`

- **Does `scripts/owner_land.py` treat CLAUDE.md and AGENTS.md as governed? No.** Its only refusal by path is
  `check_governed` (`scripts/owner_land.py:461-476`). It refuses three groups: paths in `GOVERNED_FILES`, read from
  `scripts/gate12_parity_gate.py:174-185` (ten code files, no `.md`); `HAND_LANDED_FILES` (`scripts/owner_land.py:86`:
  `agents/watcher_agent.py`, `gate12_launch.sh`, the parity gate); and `HAND_LANDED_DIRS` (`:87`: `miner/`,
  `agent_manifests/`). CLAUDE.md and AGENTS.md are in none of them, so the script would land them. Row A13 and the task
  call them governance files that the owner lands by hand. **This report keeps them on the by-hand list (section 3b).
  Whether they go through the script is the owner's choice.**
- Two things to know before landing. The wording points to "the hash survey of 2026-12-02". That survey is
  `SURVEY_FILE_HASH` in `docs/drafts/hash_policy_v1/`, which is not on main (row C9); this landing adds only the patch
  to that folder. Also, CLAUDE.md says to update it "and any pasted Project-instructions copy together" (`CLAUDE.md:4-5`),
  so the pasted copy needs the same rule 9, by the owner's hand.

### A14: old address maps (already on main; one file held)

Already landed by `e446987`. On this tree: `docs/drafts/addr_v1/MAP_OLD_ADDRESSES_REPO_20261201.md` sha256
`8b16e0b3...` ✓, `MAP_OLD_ADDRESSES_REPO.csv` `0406defb...` ✓. The hosts map
(`/mnt/scratch/tfm_worktrees/sub/20261201-213055-s39b_addrmap_hosts/docs/drafts/addr_v1/MAP_OLD_ADDRESSES_HOSTS_20261201.md`)
**is not landed here**. Row A14 holds it back because it names the public address and port forwards of the owner's
outside server, and main is mirrored publicly. That needs the owner's word. No change in this landing.

### A17: LL-7/LL-8 build records (already on main)

Already landed by `e446987` under `docs/drafts/loop_v1/`. The sha256 values on this tree match the row:
READY_LL7_SIGNED_ATTRIBUTION `a9f768b8` ✓, READY_LL8_ATTRIBUTION_CYCLE `d7fcf591` ✓, MANIFEST_LL7 `39a3542a` ✓,
MANIFEST_LL8 `bb41e85b` ✓, `X-LL7-LL8_R2_ALPHA_CLOSING_NOTE_DRAFT.md` `1679aa78` ✓. **The closing note is a draft and
was not sent.** It sits in `docs/drafts/`, not in `docs/exchange/to_beta/`. Whether it is sent is the owner's. No
change in this landing.

### A19: three relay LEDGER rows (done)

X-PWC-CACHE-RESET R1 (2026-11-18 15:57), X-LEDGER-RELEASE R1 (18:26) and X-PWC-CACHE-RESET R2 (11-19 12:40) are
restored byte for byte. The proof is a `diff` of the added lines against the source `:41-43`, which printed
"LEDGER_ROWS_IDENTICAL". Lines 1-40 of the source and of main are identical, so the insertion point is the same
place. Each row's request and reply sha256 matches the six exchange files on main
(`docs/exchange/to_beta/X-PWC-CACHE-RESET_R1_...`, `_R2_...`, `X-LEDGER-RELEASE_R1_...`, and their `from_beta/` replies).
`LEDGER.md` says it is "Written only by `scripts/beta_relay.py`" (`docs/exchange/LEDGER.md:3`). This restore is a copy of
rows that script wrote on the `rig-gpu-fault` worktree, not a new row. The `--exchange` mode of `owner_land.py`
(`:285-324`) does not fit, because there is no new round, so it goes in the worktree list.

### A12: loop overview v1.1 (not landed; the owner decides)

Source `/mnt/scratch/tfm_worktrees/sub/20261128-161320-s9a_overviewdoc/docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_1.md`,
sha256 `5850b234...` ✓, 251 lines. Its Appendix A (`:197-251`, 16 boxes and 20 arrows) is pinned to `5c0e8d2`. Main has
moved 38 commits since then (`git rev-list --count 5c0e8d2..HEAD`). A rebase of the appendix would change at least:

- **Every `TODO_CONSOLIDATED.md:NNN` citation** (in about 15 cells). They are line numbers at `5c0e8d2`. The to-do file
  has since gained section 0b and many rows, so none still points at the line it meant. The "DRAFT-1..7" rows the
  appendix proposes now have to be mapped to the section 0 items (build order `12751d0`, items 4, 6 and 7).
- **Arrow 10, Step 6 to Chapter 13, "NOT BUILT (link broken)".** `d1dfa3f` "Grading link: Step 6 seals the pool, Chapter
  13 grades it" landed afterwards, and main's loop code now passes a `seal_pool_ledger` (`agents/watcher_loop.py:1491`).
  The status and its evidence need re-reading.
- **Step 0 box and arrows 1, 3, 13.** `435a46b` (Step 0 TRSE repair F1-F3) and `62b3ad7` (Step 0 switches,
  `agents/watcher_regime_step0.py`) landed after the pin. Arrow 13 "NOT BUILT (planned)" probably changes. Not checked
  line by line (UNVERIFIED).
- **Step 2 box and arrow 5** ("repair queued; no TODO row"). Since then `4135951` (item 4, `--step2-apply`, default off),
  `e29271d` (4b), `883f39d` (4c) and `2b71e40` (Step 2-3 batch V2) have landed.
- **WATCHER box, arrows 11, 19, 20.** `62b3ad7` wired Steps 1-6 as one loop under WATCHER with an applied record
  (`agents/watcher_applied_record.py`, `agents/watcher_loop.py`).
- **Selfplay and permitted-draws boxes, arrows 15-16.** `406c889` (practice-stream library, CD-17, LL-13 fields),
  `07e018b` (random sampler through the screen) and `56c5ee7` (discovery boundary `[0, 4402)` for the cheap screen
  only) landed. Lane 3 is still branch-built and unlanded (item 6 row).
- **Draw-history box.** `2eb65de` (outcome-known log K1, K2, K5) and the K3 part of `62b3ad7`.
- **Unchanged as far as checked:** "Walk-forward gate NOT BUILT as a gate" and "Reserved back draws NOT BUILT".
  `git ls-files | grep -i walk_forward_gate` is empty on main; the Lane 1 build is unlanded (row A1).
- Also landed after the pin and possibly cited: `aa29a31` (hash policy), `fcd2aeb` (Step 5 vmap guard), `b7f2a8c`
  (Step 3 stale-chunk fix).

In short, a rebase rewrites most of the appendix's status and evidence cells. Sections 1-6 of the body were not
compared. **Land with a rebased appendix, land with the appendix marked "as of `5c0e8d2`", or drop: the owner's.**

### Other 0b rows whose Next is a documents landing

| Row | State | Done here? Reason |
|---|---|---|
| A2 | On main (`e446987`), sha256 ed418169 ✓ | Already done |
| A3 (a) | On main, `PRIOR_RECORD_LL12_LL14_20261204.md` 50d8629c ✓ | Already done |
| A7 | On main, W1A cc54f8d4 ✓, W2 754d9082 ✓, WHAT_MOVES b4708153 ✓, WHY_BLOCK0 75a3d540 ✓, PLAN_CH14_LEARNING_LOOP (no prefix cited) | Already done |
| A15 | On main, 8df52a22 ✓, 05d13eca ✓ | Already done; the rigs' applied state is still UNVERIFIED |
| A16 | On main, 1f486926 ✓ | Copy already done. The rest of its Next ("point the Console paragraph of section 0 to it") is an edit, not a copy. Left for the lead |
| A18 | On main, 99f8ec92 ✓ | Already done |
| B1, B11, B12 | On main (READY_LOOP_SELFPLAY fd34c2a4 ✓, READY_SELFPLAY_RUNH 75c0f731 ✓) | Already done |
| A14 hosts map | Not on main | Held: owner's word needed (public address) |
| A12 | Not on main | Owner's decision (above) |
| A4, A11, A20, A23 | Not on main | Next is an owner decision (land, archive, drop or keep) |
| B18 | Not done | "one catalog line": an edit to `PROJECT_FILE_CATALOG.md`, not a copy |
| C1-C12 (C4 included) | Not on main | Next is "copy and check, **or owner decision**". The section C rule (`docs/TODO_CONSOLIDATED.md`, the paragraph above table C) proposes renaming `*.log` to `*.txt`, which is not an unchanged copy, and says the owner may change the rule. Many are large log trees (C1 `fix6/logs/` 117 files). Not done; listed |
| C13, C17, C20-C24 | Not on main | Next is a backup or a durable home, not a repository landing |

---

## 3. Path list for `owner_land.py`

The worktree name is `s97d`. It passes `THREAD_RE` (`scripts/owner_land.py:102`), and the base is `~/tfm_worktrees`
(`:81`), a symlink to `/mnt/scratch/tfm_worktrees`. `owner_land.py` re-hashes every file when it prints its plan.

### 3a. Through the script (no path here is refused by `check_governed`)

```
python3 scripts/owner_land.py --worktree s97d \
  docs/TODO_CONSOLIDATED.md \
  docs/exchange/LEDGER.md \
  docs/drafts/hash_policy_v1/TODO_AND_POLICY_WORDING_V2_20261202.patch \
  docs/drafts/item6_v1/screen_trial1_evidence/arm1_final.txt \
  docs/drafts/item6_v1/screen_trial1_evidence/arm2_final.txt \
  docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md \
  docs/drafts/item6_v1/READY_S97D_DOCS_LANDING_20261204.md \
  TODO_MASTER_S147.md TODO_MASTER_S159.md \
  docs/TODO_MASTER_S101.md docs/TODO_MASTER_S114.md docs/TODO_MASTER_S120.md docs/TODO_MASTER_S122.md \
  docs/TODO_MASTER_S125b.md docs/TODO_MASTER_S126.md docs/TODO_MASTER_S127.md docs/TODO_MASTER_S132.md \
  docs/TODO_MASTER_S135.md docs/TODO_MASTER_S139.md docs/TODO_MASTER_S143.md docs/TODO_MASTER_S145.md \
  docs/TODO_MASTER_S148.md docs/TODO_MASTER_S150.md docs/TODO_MASTER_S152.md docs/TODO_MASTER_S154.md \
  docs/TODO_MASTER_S163.md docs/TODO_MASTER_S163KARG.md docs/TODO_MASTER_S170.md \
  -m "docs: screen trial 1 result (B38), rows B39-B41, boundary row hash 56c5ee7, runbook corrections; A19 ledger rows; A13 SUPERSEDED headers and patch copy (s97d)"
```

The 21 `TODO_MASTER_*` headers are part of A13 but are not governance files, so they go here. If the owner wants all
of A13 in one hand landing, move them to 3b.

sha256 of the 21 after the change:
`TODO_MASTER_S147.md` a4a6be01, `TODO_MASTER_S159.md` ca9aa50a, `docs/TODO_MASTER_S101.md` 4fd1c48c, `S114` 0949a848,
`S120` 66724636, `S122` fe73abee, `S125b` f0d45bcc, `S126` d11ef9f2, `S127` c1ed8a93, `S132` e199e122, `S135` c11c4606,
`S139` d93a7fa5, `S143` 410675b5, `S145` e32ddd4d, `S148` 476c47cc, `S150` 913ee8d5, `S152` 1e558383, `S154` ccdfe79e,
`S163` 460b3c46, `S163KARG` 48ed7a36, `S170` 3f94c66c.

### 3b. By the owner's hand (governance files; the script would accept them, see A13)

- `CLAUDE.md` (sha256 `25b82cd0...`), and the same rule 9 in the pasted Project-instructions copy
- `AGENTS.md` (sha256 `2fb348fe...`)

If both are landed in a separate commit, run `python3 scripts/todo_landing_check.py` for that commit too. C1 of the
check needs a to-do change, or `--no-todo-change-reason`, when a non-doc file such as `CLAUDE.md` changes
(`scripts/todo_landing_check.py:8-10`). A13's dated note in the to-do file covers that if they land together with 3a.

---

## 4. Part 2: today's records in `docs/TODO_CONSOLIDATED.md`

- **Discovery-boundary row (section 0).** "by this commit" → "by `56c5ee7`". A dated note says screen trial 1 ran on
  the prefix (60 launches, row B38), because the row's "no real ... GPU run with the prefix yet" is now out of date.
- **Header.** A new paragraph, "Section 0 and 0b updated 2026-12-04 evening", in the same form as the others.
- **A13, A19.** Dated notes (section 2).
- **B38.** Status changed to RUN, with the numbers checked against the evidence files.
  - Bayesian arm, `arm1_final.txt`: 30 rows, all COMPLETE, 18 with 0 survivors, 12 with survivors. The hit and expected
    columns sum to 138 and 126.05, which equals its TOTAL line (`arm1_final.txt:32`).
  - Random arm, `arm2_final.txt`: 30 rows, all COMPLETE, 26 with 0 survivors, 4 with survivors, 27 hits, 24.40
    expected (TOTAL line `arm2_final.txt:32`). The sampler seed column runs 1001-1030, 30 distinct.
  - Seed range `[0, 67108864]` = 2^26: `~/screen1_bayes_20261204/logs/screen/launch_006/optimizer.out` ("completed
    every required phase over [0, 67108864]"). Every selection block lies inside `[0, 4402)` (max block end 3792 in
    arm 1, 3657 in arm 2).
  - Per-launch time: 23 to 178 s, median 33 s. These are the "secs" lines, `t_end` minus `t_start`; launch 1 = 63 s and
    launch 25 = 178 s, checked from the files.
  - **No verdict is given.** Lead-handling: an above-expected count is not closed or called chance here. Whether B38
    also gets a `docs/LEADS.md` entry is the lead's call; this task did not edit LEADS.
- **B39 (new): S149 checkpoint against the finalizer.**
  - Anchors checked on this tree. The writer is `window_optimizer_bayesian.py:232-300` (`_accum_npz` `:244`,
    `_binary_npz` `:245`, `os.replace` onto the plain names `:284`, `:294`). The refusal is
    `utils/run_finalizer.py:1406-1412` (raise at `:1407`, in `_bootstrap_root_aliases`), called from
    `finalize_run` `:1709`. The traceback in `launch_006/optimizer.out` shows the same chain:
    `window_optimizer_integration_final.py:4048` → `run_finalizer.py:1709` → `:1407`.
  - The evidence file has "[S149-CKPT] Trial 5: NPZ checkpoint written (1,175 total, +4 new seeds)". Trial 5 is
    launch 6, zero-based, and it had 4 survivors (`arm1_final.txt:7`). The tracebacks are listed at
    `arm1_final.txt:40-41`.
  - Launches 7-30 set `PRNG_FLUSH_EVERY=1` (`/home/michael/tfm_worktrees/_read/s91/screen1_bayes_rest2.sh:2`), and so did
    the random arm (`screen1_random.sh:2`). Arm 2 shows 0 tracebacks and 0 S149 lines.
- **B40 (new): files a fresh worktree lacks.** **Correction to the brief:** the brief says Step 1 "fails" without both
  files. That was measured for `optuna_studies/` only ("unable to open database file", READY_S90D `:135-137`).
  Without `schemas/field_mappings.json`, launch 1 printed a traceback and skipped the new-format results file, but it
  finished ("Bayesian optimization complete!", `launch_001/optimizer.out`). The row says exactly that. The arm trees
  now hold a copy identical to main's (sha256 `6731bc2f...` in all three).
- **B41 (new): owner direction.** The six lines 16:36-17:18 of `OWNER_RULING_s90_landing_20261204.txt` (its lines 50-55)
  are quoted word for word. A script checked each quote as a substring of the to-do file; all six True. Status:
  DIRECTION GIVEN, design request to Beta owed.
- **Runbook.** Section 0a records the four corrections, and P04 and P06 are corrected in place, marked
  `[corrected 2026-12-04]`.
  - The staging check never printed because `ls -A` on two folders prints a `folder:` header for each, so `test -z`
    never passes. It is now a `wc -l` count per folder.
  - The `one_launch` the arms actually ran (`/home/michael/tfm_worktrees/_read/s91/screen1_funcs.sh`, sha256 5b69b3ec)
    differs from P06 by four lines: timing, and an early break when the optimizer has exited. That is recorded, not
    copied in.
- **Landing check.** `python3 scripts/todo_landing_check.py` → "todo landing check: pass against base HEAD", exit 0.
  - The first run, before the to-do edits, reported two findings. C1: non-doc files changed (`AGENTS.md`, `CLAUDE.md`,
    two root `TODO_MASTER_*`) without a to-do change. C2 at line 100: "this commit". Both were fixed by the edits above.
  - Every new or changed row has four cells, checked by a script.

---

## 5. UNVERIFIED

1. **Why the collision needs "1 to 9" survivors, and why `PRNG_FLUSH_EVERY=1` avoids it.** The brief states both. This
   task saw the S152 flush threshold default 10 (`window_optimizer_integration_final.py:307`). It also saw that
   launches 1 and 4 of the Bayesian arm (170 and 1001 survivors) ran before the setting and did not stop this way. The
   code path from the flush counter to the root files was not traced.
2. **Whether the Bayesian arm's GPU go was given in the owner's words in the ruling file.** Only the random arm's go
   (17:07) was read. Lines before 16:36 were not read beyond what B38 already cited.
3. **What the "hits" and "expected" columns of the evidence files are computed from.** This task read them as written
   by the operator's summary script, which was not read. The underlying Optuna `step1_screen` user attributes were not
   re-read.
4. **The arm trees and staging folders** (`~/screen1_bayes_20261204`, `~/screen1_random_20261204` and their `_staging_`
   folders) are one copy each and not on main. Whether they are in the state backup was not checked (row C18 says the
   backup reads only `tfm_worktrees/sub` and the api-agent worktrees).
5. **The A12 appendix changes in section 2** are from commit subjects and five spot checks, not a line-by-line re-read.
6. **The A13 wording was not compared with `OWNER_RULING_file_hash_policy_20261202.txt`.** It is applied as the patch
   has it. The row says the owner accepted it on 2026-12-02 at 07:55.
7. **`owner_land.py` was not run** (only Michael runs it, `scripts/owner_land.py:4-8`). The path list is checked
   against its code, not by a dry run.
