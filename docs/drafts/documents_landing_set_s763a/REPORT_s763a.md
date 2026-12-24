## Prior record

**Searches run** (base `6f70b93` in this worktree; `/bin/grep`, so `.json` files are not skipped):

1. Required scope `S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"`, `/bin/grep -r -l -i -E "<pattern>" $S`:
   - `nightly`: 4 files: `docs/TODO_CONSOLIDATED.md` (lines 247 and 449, read), and the proof-routine thread in `docs/exchange/` (`X-PROOF-ROUTINE_R1` request and review, `LEDGER.md`; history).
   - `TFM_SCORE|How TFM is scored`: 0 files.
   - `HANDOFF_ARCHIVE`: 0 files.
   - `on demand, with Michael`: 0 files.
   - `declared test`: 10 files: `docs/TODO_CONSOLIDATED.md` (row B215, `:502`) and exchange files (history; listed in `LEFT_ALONE.md` D).
2. Living documents for part 6: `/bin/grep -rn -i -E 'nightly|unattended' CLAUDE.md AGENTS.md docs/*.md`, lines from `docs/drafts/`, `docs/exchange/`, handoffs and reports dropped; the same with `'full proof|full-proof'`. Result in `LEFT_ALONE.md` E.
3. `/bin/grep -rn -i 'declared test' CLAUDE.md AGENTS.md docs/*.md` (outside the to-do and the old page): two hits in `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md` (`:26`, `:103`), a governing document of 2026-12-23; not changed (not in the set).
4. What changed on main since the set's base: `git log --oneline 53e23ae..HEAD` (8 commits); `git diff --stat 53e23ae HEAD --` the 17 changed files: only `CLAUDE.md` (+8 lines at `:439-446`) and `docs/TODO_CONSOLIDATED.md` changed. Read `git diff 53e23ae HEAD -- CLAUDE.md` in full and the to-do lines around every part-4 hunk.
5. `scripts/owner_land.py`: modes (`:14-29`), `safe_rel` (`:242-249`), `HAND_LANDED_FILES`/`HAND_LANDED_DIRS` (`:86-87`), the checks (`:536-587`); `GOVERNED_FILES` in `scripts/gate12_parity_gate.py:174-185`.
6. Where the landings the lead names sit: `/bin/grep -n -E '^\| B137|M1 item 20|M1 item 6'` in the to-do: B137 at `:427`; no row names "M1 item 20" or "M1 item 6" in the to-do.

**Documents that already decide or record the subject:** `CLAUDE.md` §3 (rigs and Zeus Proxmox only; owner 2026-12-07 19:42; row B127); `docs/TODO_CONSOLIDATED.md:850` (Gemini as a builder, owner 2026-12-07 14:14); `docs/TODO_CONSOLIDATED.md:247` (the proof routine of 2026-12-15 18:00, rule 3: the nightly full proof); `CLAUDE.md:430-431` and `docs/PROOF_CORE_LIST.md:5-6` (the same rule); row B215 `:502` (declared test, in force); set l030a's READY (its own prior record, kept in `~/s763a_inputs/set/READY.md`).

**Each item:**

| Item | Label |
|---|---|
| Parts 1-5 (rigs, Gemini, Kamrui numbers, B215 withdrawn, old page marked historical) | ALREADY RECORDED (set l030a and its prior record; owner 2026-12-23 5:29 PM and the advisor's ruling of 6:19 PM as quoted there). Brought up to date only. |
| The scoring page `docs/TFM_SCORE.md` | ALREADY RECORDED (advisor ruling 6:19 PM, as quoted in part 4); NEW to the repository (0 hits). |
| Part 6, the nightly run on demand with Michael's yes | Owner ruling of 2026-12-16 as given in the brief. It CHANGES A RULING as written in the repository: the owner's proof routine of 2026-12-15 18:00, rule 3 (`CLAUDE.md:430`; `docs/TODO_CONSOLIDATED.md:247`). The change is the owner's own (12-16), so it is his to have made; the 12-16 words themselves are not in any tracked file (0 hits) and I did not read the ruling file. The lead should confirm the citation before landing. |
| The handoff archive | NEW to the repository (0 hits), unchanged from set l030a. |

**Not searched:** the host, the ser8 archives, the private repository, project documents outside the repository (`claude/ADVISOR_TO_LEAD.md`, the M1 list), the ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (not in the inputs; the 2026-12-16 ruling was not read word for word), the archive's content.

---

# Report s763a: the documents landing set brought up to date

## Start checks

- `git rev-parse --short=7 HEAD`: `6f70b93`. Correct.
- `cd ~/s763a_inputs && sha256sum -c --quiet SHA256SUMS_lead`: no output, exit 0 (all 12 files match).
- `set/SHA256SUMS -c --quiet`: exit 0.
- The page: `page/TFM_SCORE_20261223.md` is 4,488 bytes, sha256 `ac2d18f0ed099c20f3255774d138ed0c3188f541eb5ac24d52ac09f67833d57b`. Matches the brief.

No step was blocked or refused.

## 1. The five diffs on HEAD

`git apply --check` of the old diffs on `6f70b93`:

| Part | Result |
|---|---|
| 1 rigs | applies; its 14 files have not changed since `53e23ae`; regenerated on HEAD, body identical to the old diff (only the `index` lines can differ) |
| 2 Gemini | applies with offset 8: hunk moved |
| 3 Kamrui | applies cleanly, same lines |
| 4 to-do | **fails** |
| 5 page | applies cleanly |

Refits (2 hunks):

| Part | File | Old line | New line | Reason |
|---|---|---|---|---|
| 2 | `CLAUDE.md` | 467 (hunk `-464`) | 475 (hunk `-472`) | The 2026-12-23 copy/move/delete rule landing (`231006a`) added 8 lines at `CLAUDE.md:439-446`, above the hunk. Sentence re-read at `:475`: same words, "Gemini writes no code that lands." Same change. |
| 4 | `docs/TODO_CONSOLIDATED.md` | 488 (hunk `-485`) | 502 (hunk `-499`) | 14 lines were added above the row since `53e23ae`, and row B222 (`684a012`) now follows B214, so the old trailing context (B214 then a blank line) no longer matches. Row B215 re-read at `:502`: byte-identical to the old diff's `-` line. The same `+` line replaces it (done with an exact one-line match, 1 match). |

Every place was re-read: only `CLAUDE.md` and `docs/TODO_CONSOLIDATED.md` changed since `53e23ae` among the set's files; `CLAUDE.md:439-446` touches none of the set's sentences. Nothing the set did not change was changed.

## 2. The page

`TFM_SCORE.md` in this folder is a byte copy of `page/TFM_SCORE_20261223.md` (`cmp` equal; sha256 as above). It lands as `docs/TFM_SCORE.md` by copy. Parts 4 and 5 already name `docs/TFM_SCORE.md` (checked in the built tree: to-do `:502`, `docs/TFM_DECLARED_TEST.md:1`).

## 3. Part 6

`part6_nightly.diff`, 2 hunks:

- `CLAUDE.md:430-431`: `3. **Full proof = a nightly unattended run on main** (nohup, CPU only), not tied to landings. A new red there is traced to its landing and fixed forward.` becomes `3. **Full proof** (nohup, CPU only, not tied to landings): The full suite list runs on main on demand, with Michael's yes, until he decides where it runs; a new red there is traced to its landing and fixed forward.`
- `docs/PROOF_CORE_LIST.md:5-6`: `There is no full-proof trigger here: the full proof is the nightly unattended run on main.` becomes `There is no full-proof trigger here. The full suite list runs on main on demand, with Michael's yes, until he decides where it runs; a new red there is traced to its landing and fixed forward.`

The brief's sentence is word for word in both. In `CLAUDE.md` I kept the item's label and "(nohup, CPU only, not tied to landings)", since those words are not about a nightly schedule; the lead can drop them (`LEFT_ALONE.md` F).

Other sentences that order such a nightly run, found and **not changed**: 3, on 2 lines, all in `docs/TODO_CONSOLIDATED.md` (`:247` twice, the record of the 2026-12-15 ruling; `:449`, row B159's status note). Listed in `LEFT_ALONE.md` E. `AGENTS.md`: none.

## 4. The "Brought current" line, and what can move before landing

Text in `READY.md`. Hunks next to lines a later landing can change (B137 at to-do `:427`; item 20; item 6):

- **Part 4** (to-do `:499-505`): its context is rows B210, B211, B212, B213, B214 and B222. A landing that edits any of those six rows (B222 is M1 item 5; item 6 may well touch it) breaks the hunk. A new row after B222, or a new "Brought current" line at the top, only shifts it. An edit of B137 in place does not touch it.
- **Part 6** (`CLAUDE.md:427-434`): context is the proof routine items 2-5. A landing that adds to the proof routine (as `231006a` did at `:439-446`) can touch it.
- **Part 2** (`CLAUDE.md:472-480`), **part 3** (`CLAUDE.md:255-267`): any `CLAUDE.md` landing in "Gemini reviews" or section 3a.
- **Part 1**: B137 (Step 3, dead rig) may touch rig-handling text: `docs/CHAPTER_3_SCORER_META_OPTIMIZER.md:1244-1250`, `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md` (four hunks), `docs/RUN4_LAUNCH_CHECKLIST.md` (five hunks), and `docs/PROJECT_FILE_CATALOG.md:996-1005` (catalog rows are often added).

How to see it, on the new main, from the repo root:

```
D=docs/drafts/documents_landing_set_s763a
for p in $D/part*.diff; do git apply --check "$p" && echo "OK $p"; done
git diff --stat 6f70b93 HEAD -- $(grep -v '^#' $D/landing_paths.txt | awk '$2=="modify"{print $1}')
```

A failing part: `git diff 6f70b93 HEAD -- <its file>` and compare the changed lines with the hunk ranges in `READY.md`, "Hunks".

## 5. Paths and the landing tool

34 paths (`landing_paths.txt`): 18 changed documents, 2 new documents (`docs/TFM_SCORE.md`, the archive), 14 record files. None is in `GOVERNED_FILES`, `HAND_LANDED_FILES` (`agents/watcher_agent.py`, `gate12_launch.sh`, `scripts/gate12_parity_gate.py`) or under `miner/` or `agent_manifests/`; all pass `safe_rel`. `owner_land.py` allows all 34 (manifest mode; the worktree mode reads only `~/tfm_worktrees/<name>/`, which this worktree is not). By hand: 0. `owner_land.py` copies whole files: the finisher applies the diffs to a tree first and lands the resulting files.

## 6. Nothing withdrawn added

No hit-rate claim was written. No sentence of the withdrawn declared test was added: the only new text about it is part 5's top line and part 4's withdrawal row, both from set l030a. The page `docs/TFM_SCORE.md` (the advisor's, copied byte for byte, not mine) names the old test's parts only to say they "no longer apply".

## Checks run

- Each part alone: `git apply --check` on the clean worktree: 6 of 6 OK.
- In order: a temporary index read from HEAD (`GIT_INDEX_FILE=... git read-tree HEAD`), parts 1-6 with `git apply --cached`: 6 of 6 OK, `18 files changed, 72 insertions(+), 80 deletions(-)`; the temporary index deleted. The one whitespace warning is part 1's Markdown line break (two trailing spaces), kept on purpose as in l030a.
- The tree from applying parts 1-6 to a `git archive HEAD` copy equals the tree I edited (`diff -rq`: only `docs/TFM_SCORE.md` differs, which is copied, not diffed).
- No test and no program of the repository was run. The temporary trees (`/tmp/s763a_tree`) are removed at the end.

## Proof and scratch folders

None left. Temporary: `/tmp/s763a_tree` (two `git archive HEAD` trees and a scratch index), removed before this report closed.
