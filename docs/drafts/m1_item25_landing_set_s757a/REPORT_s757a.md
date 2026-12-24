## Prior record

**First command.** `git rev-parse --short=7 HEAD` returned `231006a` (full `231006a0f438aaa69a759aff390ee8e0b2982b51`). **Inputs.** `sha256sum -c --quiet SHA256SUMS_lead` in `~/s757a_inputs`: exit 0, nothing printed; 46 files plus the sums file.

**Searches run**, 2026-12-24, all on `HEAD` = `231006a`:

- S1 `git grep -lE 'item 25|ITEM25|trigger_approver|X-M1-ITEM25|watcher_trigger_approval' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange 'docs/TEAM_BETA_*' CLAUDE.md` (the `TB_RULING_*` pattern also covers `TB_RULING_REQUEST_*`): one file, `docs/TODO_CONSOLIDATED.md` (row B129 at `:415`).
- S2 `git grep -nE 'item 25|items? 2[56]\b|25/26' HEAD -- 'docs/TEAM_BETA_*'`: `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:122` ("25/26 as ruled").
- S3 `git grep -lniE 'activation checklist|before the switch' HEAD -- docs/TODO_CONSOLIDATED.md docs/WATCHER_POLICIES_REFERENCE.md 'docs/TEAM_BETA_*'`: the to-do only (row B129).
- S4 `git grep -nE 'lg25|l016a|l020a|cx-lg25|watcher_retrain_grade|read_trigger_authority' HEAD -- docs`: nothing.
- S5 `git log --oneline` of `d1ec02e` and `a682fa7` with `--stat`, and `docs/drafts/b179_landing_set_20261223/`, `docs/drafts/m1_item5_landing_set_20261224/`, `docs/drafts/b161_landing_set_20261223/PROOF_LIST_B161_land.txt`: how the B179 reading and recent landings were recorded.
- S6 the cited lines of Gemini's finding 1, each read with `sed -n` on `231006a` (list in `READY_i25_land.md`, "Prior record").
- S7 for the proof list: the `/bin/grep` commands in `PROOF_LIST_i25.md`, on a `git archive 231006a` tree with the package applied.

**Documents that decide or record the subject:** row B129 (`docs/TODO_CONSOLIDATED.md:415`); the two handoffs `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_2.md:20` and `_ADDENDUM_19.md:12` (not re-read); `docs/WATCHER_POLICIES_REFERENCE.md:116-168` as the package changes it; the strategy lines `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:63`, `:122`; the rest of Gemini's finding 1, listed with what each holds in `READY_i25_land.md`.

| Item | Label |
|---|---|
| The switch at `person`, cap 3, cooldown 3, queue files under the same switch | ALREADY RECORDED (row B129, owner 2026-12-10 Q2 to Q5 and 10:23) |
| The B129 activation checklist | ALREADY RECORDED (row B129, the 2026-12-21 B193 note); one line added, nothing else |
| l016a's findings, round 2's fixes, l020a GAP 2 and GAP 3 | ALREADY RECORDED in `READY_lg25.md` (lands with the records) |
| l020a GAP 1, NIT 1 to 4; Gemini F1 to F7, Q3, Q4, Q6 as stated limits | NEW in the repository |
| My disagreement on F2 (dry-run archiving is main's behaviour, not the package's) | NEW |
| New row B223 for item 25 | NEW (number to confirm, see the end) |
| CHANGES A RULING | none |

**Not searched:** VM101, SER8, the Kamrui outside this worktree, the rig hosts, the private repository, `logs/` (ruling files are git-ignored), project files outside the repository, the M1 list itself (not in the repository), `docs/exchange/from_beta/`. No dataset, pointer, draw, ledger or key file was read.

## What was done

Nothing was run but `git`, `sha256sum`, `grep`, `sed`, `awk`, `diff`, `cmp` and `git apply` / `git apply --check` in `git archive` trees under `/tmp/s757a.RoRndx` (outside every repository; removed at the end). No test, no program of the repository, no python. No command was refused or blocked.

### 1. The READY, next revision: `READY_i25_land.md`

- Attack l020a: GAP 1 to 3 and NIT 1 to 4, each with file and line on `231006a` plus the package, and what acts under `person` (nothing) and under `watcher`.
- Gemini F2 to F7 and Q3, Q4, Q6 as stated limits, read at their lines by me. **All seven findings confirmed**, as the lead's check found for F2 to F7. I read F1 and the `pool_contract.py` part of Q4, which the lead did not: both hold. Gemini's line numbers for the package files are right on this base except small shifts I give (for example the scan's folder is `:676-679`, the dry-run neighbours `:538` and `:560`). Its line numbers for `CLAUDE.md` and the to-do had moved.
- **Where I disagree:**
  - **F2.** The dry-run archive of an audit-only selfplay file is true as written, but it is main's behaviour, not something new. On `231006a` every routed request is archived and logged after routing, dry run or not (HEAD `agents/watcher_dispatch.py:615-620`; package `:650-655`, unchanged). The package's test of it is named `..._as_head` and pins it. The package removes one dry-run archive: invalid files, `:538`.
  - **F4.** It also reaches `person`. `read_trigger_policy` runs under `person` at every scan and trigger, and does not catch `RecursionError` (`chapter_13_triggers.py:67-72`). The input that triggers it is a deeply nested `watcher_policies.json`, a tracked settings file. On main that file already breaks Chapter 13's own load (`chapter_13_orchestrator.py:258-259`).
- **What acts under `person`.** Eight behaviours (READY section "What acts while the switch says `person`"). Five of them come from Gemini's Q6 and the READY did not name them:
  - queue files wait unarchived;
  - the dry-run audit-only archive;
  - non-object JSON gives `INVALID`, and invalid files are no longer archived on a dry run;
  - manual approve and reject refuse a bound request, and `--reject` then exits 1;
  - the policy is read from disk each time, with an error line when the key is missing (WATCHER reads it from its working folder).
- **F1.** The missing documents are added to the READY's prior record, each read at its line on `231006a`.

### 2. Row B129's list

Row B129 has no list headed "before the switch goes to `watcher`". It has two lists:
- the **activation checklist**: the 2026-12-21 note that put B193 on it, and `docs/WATCHER_POLICIES_REFERENCE.md:163-166` ("Keep the other B129 conditions in the activation record");
- the **BEFORE SWITCH-ON list for B109**, which belongs to the loop-back switch.

I added one bracketed note to the activation checklist, at the head of B129's status cell. It names the six limits that act only under `watcher`, each with file and line:
- the receipt read error;
- the two working folders;
- nested JSON;
- the false refusal beside a later approval;
- the untested child journal;
- the withdrawn draw.

It adds no gate, wait or authority, and says so.

### 3. The to-do: `todo_edit.diff`

There are three changes. Old and new text are in the diff; it applies with `git apply --check` on `231006a`.
- **Top.** A new "Brought current 2026-12-24 at this commit" line for item 25. The line written by `231006a`, "at this commit", gets its hash: "at `231006a`".
- **Row B129.** The note of point 2.
- **New row B223** after B222: what is built, what acts under `person`, the stated limits, and the status "DONE this commit (2026-12-24)" with builder, attackers and Gemini. Record: this READY, the Gemini review and the owner ruling file.

Against `scripts/todo_landing_check.py`, by reading (`:1-24`, `:153-283`) and by matching its patterns with `grep -P`, not by running it:

| Check | Result |
|---|---|
| C1 | Non-doc files change, and so does the to-do. Pass |
| C2 | B223 says "this commit" and is a new row: a NOTE, not a FAIL. B129 does not say it |
| C3 | The only landing reference in the changed rows is B129's existing "landed `6ccc4f3`", which resolves. B223 cites `b6f5e60` after "base", which is not a keyword; it resolves anyway |
| C4 | The first currency match in the first 30 lines is "at `231006a`" (line 7). It is an ancestor of the base, 0 behind, or 1 if the exchange commit lands first. Limit 15 |
| C5 | Neither status starts with LANDED. Not applicable |
| C6 | Neither status says NOT BUILT or NOT STARTED. Not applicable |

The finisher runs the script itself; it is on the proof list.

### 4. The exchange

These are byte copies of `gemini/`:
- `exchange/to_gemini/X-M1-ITEM25_R1_ALPHA_REVIEW_REQUEST_trigger_approver.md`, sha256 `ce8e199f…`, the value the ledger line records;
- `exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md`, `c221d138…`, as the ledger records;
- `exchange/gemini_ledger.diff`, the relay's one ledger line, which applies on `231006a`.

The request cites a records folder, `docs/drafts/item25_gemini_r1_20261224/`, with eight files. All eight are copied byte for byte into `records/item25_gemini_r1_20261224/`, and every hash matches the request's table. The three attack test files keep their `.py.txt` names, so no stray `.py` enters the tree.

**How B179's reading landed** (`d1ec02e`, 2026-12-23 13:35) was one commit headed "exchange: X-B179-FINAL-GRADE-TARGET_R1 … (REVIEW RECEIVED …); records". It held:
- `docs/exchange/to_gemini/X-B179-…_REQUEST_second_reading.md`;
- `docs/exchange/from_gemini/X-B179-…_GEMINI_REVIEW.md`;
- `docs/exchange/GEMINI_LEDGER.md` (+1 line);
- eight record files in `docs/drafts/b179_gemini_r1_20261223/`.

Only documents were in it. B179's code landed later and alone (`a682fa7`, 21:56, with B161 between).

`scripts/owner_land.py`'s exchange mode takes Beta's ledger, `to_beta/` and `from_beta/` only (`:89-92`, `:330-345`). The Gemini files therefore go by hand or by manifest, as B179's did.

**Recommendation: alone, and before the landing.** Three reasons:
- B223 and the READY cite `docs/exchange/from_gemini/…`, which must exist first.
- A documents-only commit keeps the BASE cache of `231006a` valid (proof routine item 2).
- It is the B179 form.

### 5. The landing set

- **`package_i25_land.diff`** is `package_lg25.diff` regenerated against `231006a`.
  - With hunk headers and `index` lines removed, the two diffs are identical byte for byte (`diff` exit 0). The changed lines are the package's own.
  - Only the four hunk headers of `chapter_13_orchestrator.py` move (+95 for three, +100 for the last), and its pre-image blob changes (`1b36876` to `f758e39`). These are B161's insertions, `56515f3`.
  - It applies with `git apply --check` on a fresh `git archive 231006a` tree.
  - After applying, all eight files equal the eight sha256 in the Gemini request's table. This includes `chapter_13_orchestrator.py`, `5fd41137…`. Seven also equal the builder's READY; the eighth differs there only by B161. So the bytes Gemini reviewed are the bytes that land.
- **Paths with sha256 and line count:** `landing_paths.txt`, 27 paths:
  - the landing commit (A): 8 package paths, the to-do, and 7 files of this folder;
  - the exchange commit (B): 3 exchange paths and 8 records.
- **`scripts/owner_land.py`.** Its rule refuses only these paths (`HAND_LANDED_FILES`, `HAND_LANDED_DIRS` at `:85-87`; `check_governed` at `:535-550`):
  - `GOVERNED_FILES` from `scripts/gate12_parity_gate.py:174-185`;
  - `agents/watcher_agent.py`, `gate12_launch.sh` and `scripts/gate12_parity_gate.py`;
  - anything under `miner/` or `agent_manifests/`.

  None of the 27 paths is among them, so it takes all of A. B is outside its exchange mode (above).
- **Proof list:** `PROOF_LIST_i25.md`, 70 lines:
  - A: 50 test files that import or name a changed path;
  - B: 9 more from `docs/PROOF_CORE_LIST.md`;
  - C: 7 more that name the to-do or its check;
  - D: 4 end-to-end files that start `scripts/walk_forward_gate.py`, which loads `agents/watcher_dispatch.py` through `agents/__init__.py:32`.

  Every test I found that starts WATCHER or Chapter 13 itself is already in A. Four files are VM101 only; the rest may run on VM101, the Kamrui or SER8 under their rules.
- **No test has ever run on a base after `b6f5e60`.** The builder and both attackers ran on `b6f5e60` trees, Gemini ran nothing, and I ran nothing. The landing proof will be the first run on `231006a`.

### 6. Hit rate

No hit-rate claim is made, and nothing is judged by whether a seed is found. Nothing here measures hit rate.

## Files in `docs/drafts/m1_item25_landing_set_s757a/`

| File | What it is |
|---|---|
| `READY_i25_land.md` | The READY, next revision |
| `PROOF_LIST_i25.md` | The proof list |
| `landing_paths.txt` | The 27 paths |
| `package_i25_land.diff` | The package against `231006a` |
| `todo_edit.diff` | The to-do edit |
| `REPORT_s757a.md` | This report |
| `exchange/` | The three exchange files (byte copies) |
| `records/item25_gemini_r1_20261224/` | The eight records (byte copies) |
| `SHA256SUMS` | Every file above |

The landing commit takes only the top-level files. `exchange/` and `records/` are the sources for the exchange commit. Delete them after its byte check, under the owner's clean-up rule (`CLAUDE.md` proof routine item 5). Their lines in `SHA256SUMS` then name files that are gone; the finisher may regenerate the sums for the top level at that point.

Proof and scratch folders: `/tmp/s757a.RoRndx` (removed at the end of this job). None left.

## Open for the lead

1. **Row number.** I used B223. B216 to B221 do not appear anywhere in the repository's docs; if they are held outside it, renumber.
2. **Which B129 list.** I added the line to the activation checklist, not to B109's BEFORE SWITCH-ON list.
3. **In-process importers.** Whether the 41 test files that load `agents/watcher_dispatch.py` through an in-process `agents` import should join the proof. The rule's letter does not ask for them.
