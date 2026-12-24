## Prior record

Searches, documents found and labels: `REPORT_s763a.md`, "Prior record" (same folder), run on `6f70b93`. In short: parts 1-5 and the page are ALREADY RECORDED (set l030a; owner 2026-12-23 5:29 PM; advisor ruling 6:19 PM); the page and the archive are NEW to the repository; part 6 CHANGES the owner's proof-routine rule 3 of 2026-12-15 18:00 as written (`CLAUDE.md:430`, `docs/TODO_CONSOLIDATED.md:247`), by his own ruling of 2026-12-16 as given in the brief; the 12-16 words are in no tracked file and were not read. Not searched: the host, the ser8 archives, the private repository, project documents outside the repository, the ruling file.

---

# READY: documents set s763a (set l030a brought up to date)

Base: `6f70b93c201bb898f055499b6dd2f2122d0befb3`
Proof and scratch folders: none. Work only in `docs/drafts/documents_landing_set_s763a/` of the worktree `/home/michael/.local/state/api-agents/worktrees/20261224-094704-s763a`. Temporary trees in `/tmp/s763a_tree`, removed. No program or test of the repository was run.

## What each part does

1. **`part1_rigs.diff`** (14 documents, 25 hunks): the rigs boot Proxmox only, CT100 starts at boot, no rig boots Ubuntu, rig-6600c is a clone with no difference (owner 2026-12-23 5:29 PM). Same text as l030a.
2. **`part2_gemini.diff`** (`CLAUDE.md:475`): "Gemini writes no code that lands" replaced by the owner's "Gemini may build" words (12-19 10:11 AM) and the 12-21 5:48 PM block. Same text as l030a; hunk moved from `:467`.
3. **`part3_kamrui.diff`** (`CLAUDE.md:258`): Kamrui numbers of 2026-12-23 (six jobs, 4 GB each, no swap, 8 GB available). Same as l030a.
4. **`part4_todo.diff`** (`docs/TODO_CONSOLIDATED.md:502`): row B215 WITHDRAWN, pointing to `docs/TFM_SCORE.md`. Same row text as l030a; hunk refitted (was `:488`; new row B222 below it).
5. **`part5_page.diff`** (`docs/TFM_DECLARED_TEST.md:1`): marked historical, pointing to `docs/TFM_SCORE.md`. Same as l030a.
6. **`part6_nightly.diff`** (`CLAUDE.md:430-431`, `docs/PROOF_CORE_LIST.md:5-6`), new: the nightly unattended run replaced by "The full suite list runs on main on demand, with Michael's yes, until he decides where it runs; a new red there is traced to its landing and fixed forward."

Plus two byte copies: `TFM_SCORE.md` -> `docs/TFM_SCORE.md` (4,488 bytes, sha256 `ac2d18f0ed099c20f3255774d138ed0c3188f541eb5ac24d52ac09f67833d57b`), and `archive/TFM_HANDOFF_ARCHIVE_20261211_20261219.md` -> `docs/TFM_HANDOFF_ARCHIVE_20261211_20261219.md` (388,171 bytes, sha256 `301770e37c6844d74c689df95b200c94a8e691364f6a029125903fa0cbaf9567`).

## Hunks (base `6f70b93`)

| Part | File | Range |
|---|---|---|
| 1 | `docs/CHAPTER_12_WATCHER_AGENT.md` | `-914,8` |
| 1 | `docs/CHAPTER_1_WINDOW_OPTIMIZER.md` | `-1433,7` |
| 1 | `docs/CHAPTER_3_SCORER_META_OPTIMIZER.md` | `-1244,7` |
| 1 | `docs/CHAPTER_4_FULL_SCORING.md` | `-374,8` |
| 1 | `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md` | `-87,7`; `-941,11`; `-992,8`; `-1623,20` |
| 1 | `docs/COMPLETE_OPERATING_GUIDE_v2_0.md` | `-69,13` |
| 1 | `docs/MCP_TOOLS_REGISTER_20261119.md` | `-27,12` |
| 1 | `docs/PROJECT_FILE_CATALOG.md` | `-996,10` |
| 1 | `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md` | `-72,10`; `-218,7` |
| 1 | `docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md` | `-74,7`; `-124,7` |
| 1 | `docs/RUN4_LAUNCH_CHECKLIST.md` | `-15,7`; `-58,18`; `-79,12`; `-196,8`; `-569,6` |
| 1 | `docs/S172_INFRASTRUCTURE_INTERFACE_v1_0.md` | `-31,11` |
| 1 | `docs/TELEGRAM_NOTIFICATION_SYSTEM_REFERENCE.md` | `-19,8`; `-235,7`; `-254,7` |
| 1 | `docs/VM101_HEADLESS_STARTUP_20261119.md` | `-16,7` |
| 2 | `CLAUDE.md` | `-472,7` |
| 3 | `CLAUDE.md` | `-255,9` |
| 4 | `docs/TODO_CONSOLIDATED.md` | `-499,7` (context rows B210, B211, B212, B213, B214, B222) |
| 5 | `docs/TFM_DECLARED_TEST.md` | `-1,3` |
| 6 | `CLAUDE.md` | `-427,8` |
| 6 | `docs/PROOF_CORE_LIST.md` | `-3,7` |

31 hunks. Sentence places: `CHANGED_SENTENCES.md` (33 rows). Left alone: `LEFT_ALONE.md` (A for the advisor, 5 open; B program lines for a later code landing; C, D history; E other nightly sentences, 3; F the part 6 wording choice).

## Apply checks (worktree clean, base `6f70b93`)

```
alone OK      part1 .. part6   (git apply --check, each on the clean tree)
in order OK   part1 .. part6   (temporary index from HEAD, git apply --cached in order)
 18 files changed, 72 insertions(+), 80 deletions(-)
```

One whitespace warning on part 1, line 143: the Markdown line break (two trailing spaces) of l030a, kept on purpose.

## For the finisher

Main will move before this lands (B137, item 20, item 6 first). On the new main, first:

```
D=docs/drafts/documents_landing_set_s763a
for p in $D/part*.diff; do git apply --check "$p" && echo "OK $p"; done
git diff --stat 6f70b93 HEAD -- $(grep -v '^#' $D/landing_paths.txt | awk '$2=="modify"{print $1}')
```

Most at risk: part 4 (any edit to rows B210-B214 or B222), part 6 (any addition to the proof routine in `CLAUDE.md`), and in part 1 the Chapter 3, Chapter 9, RUN4 checklist and catalog hunks if B137 touches rig text. A failed part is refitted to the same words; nothing else changes.

Apply (repo root, in this order; any subset):

```
D=docs/drafts/documents_landing_set_s763a
git apply $D/part1_rigs.diff
git apply $D/part2_gemini.diff
git apply $D/part3_kamrui.diff
git apply $D/part4_todo.diff
git apply $D/part5_page.diff
git apply $D/part6_nightly.diff
cp $D/TFM_SCORE.md docs/TFM_SCORE.md
cmp $D/TFM_SCORE.md docs/TFM_SCORE.md
cp $D/archive/TFM_HANDOFF_ARCHIVE_20261211_20261219.md docs/TFM_HANDOFF_ARCHIVE_20261211_20261219.md
cmp $D/archive/TFM_HANDOFF_ARCHIVE_20261211_20261219.md docs/TFM_HANDOFF_ARCHIVE_20261211_20261219.md
```

Paths: `landing_paths.txt`, 34; all allowed by `scripts/owner_land.py`; none by hand.

The one "Brought current" line for the top of `docs/TODO_CONSOLIDATED.md` (text only; not in part 4; the finisher adds it at the landing and edits it to the parts actually landed):

> **Brought current 2026-12-24 at this commit** by the lead: documents set s763a (set l030a brought up to date on `6f70b93`), documents only: the rigs boot Proxmox only and rig-6600c is a clone (owner 2026-12-23 5:29 PM) in the rule and reference documents; `CLAUDE.md` Gemini line (Gemini may build) and section 3a Kamrui numbers (six jobs, 4 GB each, no swap, 8 GB available; owner 2026-12-23 8:36 AM and 10:27 AM); row B215 WITHDRAWN, the declared test replaced by "How TFM is scored", `docs/TFM_SCORE.md` (advisor ruling 2026-12-23 6:19 PM); the full suite list runs on main on demand with the owner's yes, no nightly unattended run (owner 2026-12-16), in `CLAUDE.md` proof routine item 3 and `docs/PROOF_CORE_LIST.md`; the standing-rulings record of 2026-12-15 18:00 in this file (rule 3) and row B159's status note are left as written; the handoff archive of 2026-12-11 to 2026-12-19 added as `docs/TFM_HANDOFF_ARCHIVE_20261211_20261219.md`; record `docs/drafts/documents_landing_set_s763a/READY.md`. No other row changes. Section 1 counts not recomputed.

`CLAUDE.md` asks that any pasted Project-instructions copy be updated with it (parts 2, 3, 6).

## Files here

`part1_rigs.diff` to `part6_nightly.diff`, `TFM_SCORE.md`, `archive/TFM_HANDOFF_ARCHIVE_20261211_20261219.md`, `CHANGED_SENTENCES.md`, `LEFT_ALONE.md`, `landing_paths.txt`, `READY.md`, `REPORT_s763a.md`, `SHA256SUMS` (paths relative to this folder; it does not hash itself).
