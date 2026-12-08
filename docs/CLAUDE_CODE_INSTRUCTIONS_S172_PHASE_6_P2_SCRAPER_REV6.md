> **STATUS (added 2026-12-08, task s139b):** REV6 DRAFT, not owner-approved, not Beta-reviewed, nothing built; copied byte-for-byte below this line from `TW/_staging/scraper_check/rev6/…_REV6_DRAFT.md` (sha256 2d145d85f7f6cc59840d0521cce960bee7ff5be26e2238fd0aa6f099de9f5d3e); REV4 (`docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER.md`) stays the tracked brief; needed edits: `docs/drafts/scraper_6p2/S139B_REPORT_20261208.md`.
# CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER.md — REV6 (DRAFT, not owner-approved)

**S172, work item 6-P2: a safe dataset scraper with append-only, immutable dataset publication.**

- Written 2026-11-26 by a Team Alpha task agent in a sandbox. Staged at
  `~/tfm_worktrees/_staging/scraper_check/rev6/`. Not in the repo. Nothing here is built.
- Base commit: `95fa8fa` (main). Replaces the staged REV5
  (`~/tfm_worktrees/_staging/scraper_check/rev5/…_REV5_DRAFT.md`), which Beta reviewed as
  X-6P2-SCRAPER R1 (`docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md`). REV4 is still the
  tracked file (`docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER.md`).
- **Authority:** `docs/DATASET_PUBLICATION_SCHEMA_v1.md` (FROZEN, `manifest_schema_version: 1`). Where
  this brief and the schema differ, the schema wins (REV4 :7-8, kept).
- **Beta is not binding** (CLAUDE.md, opening paragraph). Every Beta point below was checked against
  the code or record it cites before it was accepted or declined (§0.2).
- The yardstick: nothing here judges TFM. The scraper's job is to keep TFM's input correct, complete,
  and unseen until released, so hit rate against `k/1000` on draws the sieve never saw can be measured
  honestly.
- **Unseen-draw rule for this document:** no draw value dated after `2026-02-26 midday` appears here.
  Only keys and counts.

---

## Prior record

### Searches run (scope: worktree at `95fa8fa` unless stated)

REV5's searches 1-8 are carried by reference (REV5 "Prior record", items 1-8; they covered
`docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING*`, `docs/exchange/`, `docs/LEADS.md`,
`docs/BACKLOG.md`, `docs/TODO_CONSOLIDATED.md`, the LEDGER and DEFERRED files, and the staging plan's
search of all of `docs/`). Added this session:

1. `cat docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md` and
   `docs/exchange/to_beta/X-6P2-SCRAPER_R1_ALPHA_REVIEW_REQUEST_rev5_design.md` (read in full).
2. Finding 1's records, read at the cited lines:
   `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:42-59`,
   `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:42-66`,
   `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:1-30`,
   `docs/TEAM_ALPHA_APPEND_ONLY_SIMPLIFICATION.md:108-126`.
3. `/bin/grep -rln "run_daily3scraper" docs` → 8 files; read the hits in
   `docs/TEAM_ALPHA_DATASET_LIFECYCLE_FINDINGS.md:71-92,160-167`, `docs/TFM_PROJECT_FACTS_SKILL.md:608-626`,
   REV4 §10 (`:272-280`).
4. `/bin/grep -rn -i "twelve acceptance|twelve requirement" docs` → only
   `docs/TEAM_ALPHA_APPEND_ONLY_SIMPLIFICATION.md:120` and an unrelated brief. **The text of the twelve
   runner requirements is not in the repository** (also checked
   `docs/SESSION_CHANGELOG_20260817_GOVERNANCE_RULINGS.md`: no hit).
5. Code read at Beta's lines: `miner/dataset_authority.py:68-95,194-210,329-475,477-578,1166-1185,1270-1280`;
   `scripts/verify_dataset_publication.py:36-60,79-95,110-256,262-280`; `window_optimizer.py:2078-2100`;
   `agents/watcher_agent.py:894-928`; `prediction_generator.py:940-945,1027-1033`;
   `dataset_split.py:34-43`; `backtest_pools.py:26-35`; `evaluate_pools.py:17-20,54-58`;
   `draw_ingestion_daemon.py:44-53`; `agent_manifests/prediction.json:180` (via `/bin/grep`);
   `scripts/diagnostics/e2e_grader.py:305-336,500-525,1196-1197`; `utils/run_finalizer.py:1580-1598`;
   `tests/test_s172_phase4_coordinator.py:1619-1632`.
6. `/bin/grep -rln -i "sealed pool|seal_pools|pools_sha256|pool_seal" --include=*.py .` → only
   `scripts/diagnostics/` files and their tests. **No live pool-sealing step exists** for new draws;
   the grader takes `--pools-sha256` (`e2e_grader.py:1196-1197`) and the walk-forward seals by index
   (`e2e_walk_forward.py:49,822`).
7. `git check-ignore -v --no-index` on six hypothetical staging and log paths (§12).
8. Synthetic probe of the resolver (§11; `probe/probe_pointer_swap.py`, output `probe/probe_output.txt`).
9. Owner ruling read: `~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_next_work_20261126.txt`,
   last entries (13:58-14:03 PST).

### Documents that already decide, authorise, schedule or record this subject

REV5's table is kept. Added (Beta Finding 1, verified):

| Document | What it holds |
|---|---|
| `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md` §2 (:42-59) | One-time freeze at run start; dispatch only the absolute immutable path; a pointer change during a run must not alter that run. |
| `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md` §1 (:44-65) | Identity is resolved from the pointer at run start and frozen; nodes verify against the frozen value. |
| `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` owner amendment 2026-11-24 (:10-26) | Selfplay may use eligible historical draws; it never sees live outcomes or the back draws reserved for the walk-forward gate. |
| `docs/TEAM_ALPHA_APPEND_ONLY_SIMPLIFICATION.md` §6 (:115-124) | `run_daily3scraper.py` is a governed 6-P2 deliverable "with the twelve acceptance requirements, including the timer-versus-daemon declaration". |
| `docs/exchange/to_beta/X-E2E-GRADER_R1_ALPHA_REVIEW_REQUEST_grader_first_form.md` Q5, Q6 (:114-128) | Grader digest extension (Q5) and real-time cutoff (Q6): both open. Option C depends on both (§5.4). |
| `logs/e2e_session/OWNER_RULING_next_work_20261126.txt`, 13:58-14:03 PST | **Owner ruling: release option C** (§5). |

### Labels for what REV6 raises

| Item | Label |
|---|---|
| Release rule = option C; backlog is development data; counted test date later | **ALREADY RECORDED** (owner ruling 2026-11-26, above). Not a REV6 decision. |
| What must be built for C (seal ledger, grade record, delay config) | NEW |
| Draw numbers checked in physical order; stored order kept | NEW (answers Beta Q4) |
| Physical-order prefix walk closes the absent-from-every-source hole | NEW (answers Q3) |
| One rule for a failed required page | NEW (answers Q8; plan §2 A15 already required stopping) |
| Release-boundary check for named files, and the reader list | NEW (answers Q6) |
| No-values rule over every output path, including the existing verifier | NEW (answers Q7) |
| Chain verifier: scope stated honestly | NEW (answers Q9) |
| Pointer snapshot mixing (Beta Finding 2) | NEW; a separate fix, not a 6-P2 unit (§11) |
| Raw HTML staging dirties the tree (Beta Finding 3) | NEW (§12) |
| Runner requirement and 6-P3 | **CHANGES A RULING if moved** (append-only §6); owner decision (§10) |
| Selfplay eligibility separate from release | ALREADY RECORDED (selfplay contract amendment); REV6 only says the scraper does not decide it |

### Not searched

The live tree's untracked files other than the owner-ruling log; the live dataset, pointer and service;
Run I state; ser8; the private repository; chat-only Beta rulings (this is where the twelve runner
requirements most likely live, [UNVERIFIED]); project files outside the repository; the source websites
(no network); `~/piece_matcher_project/` (never opened, by rule); any file whose name contains
`CONTAINS_UNSEEN` (never opened, by rule).

---

## 0. REV5 → REV6

### 0.1 Kept unchanged

REV5 §2 transaction (with the Q1 additions in §2), §3.1 source table, §3.2 acceptance rule, §3.5 overlap
rule, §6 historical corrections, §7 politeness defaults, §8 modes, §9.7 fresh-copy proof (extended), and
every REV4 gate and mutant. REV4 §2 option (a) for the `2026-02-26` transition is still binding.

### 0.2 Beta R1, point by point

"Verified" means Alpha read the cited code or record this session, or ran a synthetic probe.

| Beta item | Beta position | Verified? How (file:line) | Alpha | Reason | REV6 section |
|---|---|---|---|---|---|
| Finding 1 — missing records | add P0.5 §2, provisioning §1, selfplay amendment, append-only §6 runner | Yes. Read all four (Prior record, search 2). | **ACCEPTED** | Each says what Beta says. | Prior record; §5.6; §10 |
| Q1 — immutable files | NO OBJECTION; add exclusive temp, lineage+digest under lock, adoption checks, `manifest_schema_version`, step 11 = visibility | Yes. `REQUIRED_MANIFEST_FIELDS` includes `manifest_schema_version` (`miner/dataset_authority.py:86-93`); REV5 field list (REV5:160-162) omits it. | **ACCEPTED** | All five are tightenings of the same design. | §2 |
| Q2 — independence | NEEDS EVIDENCE: dry-run keys-and-counts report over named scenarios | Partly. The upstream-sharing claim is INFERENCE in `r7_deep.txt` (REV5:207); O's depth is [UNVERIFIED] (REV5:208). | **ACCEPTED** | Agreement rates cannot prove independence; a dry-run report is cheap and needs no values. | §3.6 |
| Q3 — absent-everywhere hole | OBJECTION | Yes, by reasoning on REV5 §3.4 (REV5:238-243): a key no source reports never enters quarantine, so nothing cuts at it. | **ACCEPTED** | Real hole. Closed by walking draw numbers in physical order (§4). | §4 |
| Q4 — draw-number order | OBJECTION | Yes. Stored order is evening first within a date (`X-E2E-GRADER_R1` request :122-124; `docs/CHAPTER_2_SOURCE_MAP_v1.md:203-205` as cited there). REV5 anchored on "the last published record" (REV5:262-264), which is the midday, the lower number. | **ACCEPTED** | REV5's rule rejects every normal two-session append. | §4 |
| Q5 — precedence | OBJECTION | Yes. REV5 §3.3 (:231) makes a disagreement a quarantine; §9.2 item 4 (:448) makes a U split a global `SOURCE_CONFLICT`. | **ACCEPTED** | The two rules conflict. REV6 picks one per case. | §3.3; §9.2 |
| Q6 — release and readers | OBJECTION: explicit staged path accepted | Yes, by probe. Pointer names v1; an unreleased version file named directly resolves (`resolution_source=explicit_version`); a `_CONTAINS_UNSEEN` file named directly resolves (`explicit`) (`probe/probe_output.txt` lines C-E; code `miner/dataset_authority.py:530-578`). Readers checked: `prediction_generator.py:943-944,1028-1032`, `agent_manifests/prediction.json:180`, `dataset_split.py:36-42`, `backtest_pools.py:27-34`, `evaluate_pools.py:19,55-57`, `draw_ingestion_daemon.py:45-52`. | **ACCEPTED** | A name marker enforces nothing. | §5.2 |
| Q7 — diagnostics | OBJECTION: verifier prints untrusted endpoint fields | Yes. V6/V7 format the whole manifest `first_draw`/`last_draw` objects, and a non-dict array element whole (`scripts/verify_dataset_publication.py:213-233`); the reporter prints details unless `--quiet` (`:83-91`). **One correction:** in `--quiet` the CLI prints only check id and description, not the detail (`:271-273`). | **ACCEPTED** (with that correction) | The leak is real in default mode. | §5.3 |
| Q8 — partial-session failure | OBJECTION | Yes. REV5 §7 (:400-406) withdraws votes per source and stops only on failure "from every source". | **ACCEPTED** | One required failure must stop the write. | §7 |
| Q9 — verifier | OBJECTION: A1 scope; authority union; chain cannot be proved from arrays | Yes. A1 compares the alias to the current version (`verify_dataset_publication.py:247-250`); no lineage-id check in V-checks (`:130-233`); a version file holds only records, so it cannot show what its manifest declared. | **ACCEPTED** | | §9.3; §9.4 |
| Q10 — gates and mutants | OBJECTION | Yes. Gate 22 filters `.py` only (`tests/test_s172_phase4_coordinator.py:1626-1627`). | **ACCEPTED** | | §9.6; §9.7 |
| Q11 — historical corrections | NO OBJECTION | Not needed. | — | | §6 unchanged |
| Q12 — record | SUGGESTION: carry grader Q5 and Q6 | Yes (`X-E2E-GRADER_R1` request :114-128). | **ACCEPTED** | Option C depends on both. | §5.4 |
| Finding 2 — pointer swap | NEW defect in existing code | Yes, by probe. A swap after the parse gives dataset digest of v1 and manifest digest of v2 (`probe/probe_output.txt` line B; parse at `miner/dataset_authority.py:337-338`, re-hash by path at `:469`). | **ACCEPTED** as a defect; **DECLINED** as a 6-P2 unit | It is a `miner/` fix to pre-existing code; own brief, own review. It must land before the first publication. | §11 |
| Finding 3 — HTML in staging | NEW | Yes. `git check-ignore --no-index`: a marked `.json` in `data/dataset_staging/` is ignored by `.gitignore:41`; a marked `.html` and a `.txt` there are **not ignored**. | **ACCEPTED** | | §12 |

**Declined in full: none.** One partial: Finding 2 is accepted as a defect but placed outside 6-P2.

### 0.3 Other changes

| # | Change | Why |
|---|---|---|
| C1 | §5 rewritten around the owner's option C ruling; REV5's open options list (REV5 §5.4) removed | Owner ruling 2026-11-26 13:58-14:03 PST. |
| C2 | New unit U0 (release boundary) and a pre-publication dependency (Finding 2 fix) | §5.2, §11. |
| C3 | The scraper refuses to start on the old `--json/--recent` flags with a clear message | Avoids a silent mode change for anyone with the old command in a note. |

---

## 1. What is true today

REV5 §1 items 1-6 kept (old scraper overwrites and its parser finds 0 rows; service off; dataset 18,068
records ending `2026-02-26 midday`; no writer exists; source counts; publication one will hit
`G-VERSION-ONE-CASE` if `2026-02-26 evening` is confirmed). Added:

7. **The resolver accepts any explicitly named file.** A name in version form is checked only against
   its own digest (`miner/dataset_authority.py:530-562`); any other existing path is frozen as-is
   (`:564-578`). Neither path asks whether the pointer names it or whether it holds unreleased draws.
   Measured on synthetic files (`probe/probe_output.txt` C, D).
8. **Four direct readers open a dataset with plain `open()`** and never call the resolver:
   `prediction_generator.py:1028`, `backtest_pools.py:29`, `evaluate_pools.py:19`,
   `dataset_split.py:42` (the last one always reads the frozen alias, `:36`).

---

## 2. Dataset lineage (REV5 §2 kept, with Beta Q1 additions)

The 12-step transaction is kept. Added:

- **Manifest fields** include `manifest_schema_version: 1` (required by
  `miner/dataset_authority.py:86-93` and `scripts/verify_dataset_publication.py:43-56`).
- **Step 5:** the temporary file is created with exclusive creation (`O_CREAT|O_EXCL`); a name clash
  fails the run. Step 8's `os.link` already refuses an existing final name.
- **Step 3, under the lock:** the new version's manifest carries the **current** lineage id and the
  **full** sha256 of the validated predecessor, both read in step 2, never earlier.
- **Orphan adoption** (crash between steps 8 and 11): adopt only if the orphan's full bytes equal the
  bytes the run would write now, and the current version is an exact record prefix of it. Otherwise fail
  closed (REV4 §6.1).
- **The release check (§5) runs before step 5 and again before adoption.** An adopted orphan is a
  publication like any other.
- **Step 11 is the visibility point.** Step 10 only prepares the manifest. Nothing is released until the
  `os.replace` in step 11.

---

## 3. Sources and independence

§3.1 source table and §3.2 acceptance rule: REV5 kept (N = lottery.net; U = lotterycorner +
lotteryextreme, one vote; O = calottery API).

### 3.3 Disagreement rules (replaces REV5 §3.3; answers Q5)

One rule per case:

| Case | Outcome |
|---|---|
| Only one independent source reports a **new** key | quarantine `SINGLE_SOURCE` |
| Two independent sources disagree on a **new** key | quarantine `SOURCE_DISAGREE` |
| The two U sub-sources disagree on a key | **U gives no vote for that key.** Key-specific, not global. Reported as `U_INTERNAL_CONFLICT` (key only). The key is then judged on N and O alone. |
| Any independent vote (N, O, or an agreed U) differs from a **published** key | halt `CORRECTION_REQUIRED` (REV4 §5, kept). A U internal split alone on a published key does **not** halt; it is reported. |
| Any valid sighting, by any single source, of a key that would sort **inside** the published sequence | halt `NON_APPEND_INSERTION_REQUIRED` (REV4 §2 requires this for the transition sighting; REV6 applies it to every interior key). No pointer move. |

Why U's split is key-specific: lotteryextreme is known to misfile rows (`r7_deep.txt`, REV5:207); a
global halt would stop every run on a known source defect.

Quarantined keys are written (with sources and values) only to a staging file (§5.3, §12) and reported
by key and reason.

### 3.4 (removed; replaced by §4)

### 3.6 Evidence before the first publication (answers Q2)

Before the owner is asked for the first publication, one owner-run **dry run** produces a keys-and-counts
report (no values) for each of these scenarios, on real sources:

1. an ordinary recent interval;
2. a catch-up that crosses O's depth limit;
3. a session outage simulated by withholding one source in the run plan;
4. an N/U disagreement while O is withheld (shows the effect of the no-dissent rule).

Each report gives: agreeing pairs per key, held keys with reason, coverage per source, and the oldest
unresolved key. The report also records the upstream evidence for each counted pair (today: INFERENCE
only for U, `r7_deep.txt`). Whether that evidence is enough is an owner decision (§14 item 4).

---

## 4. Draw numbers and the publishable prefix (replaces REV5 §3.4 and §4; answers Q3, Q4)

### 4.1 Two orders, kept apart

- **Physical order** = real time: on each date, midday before evening. Draw numbers increase in this
  order (O: the lower number on a date is midday, `r5_alt.txt`).
- **Stored order** = the dataset's canonical order: within a date, evening is stored before midday
  (grader request :122-124). Stored order is never changed (ruling cited there, `docs/BACKLOG.md:105-120`).

Continuity is checked **only in physical order**. Records are written **only in stored order**.

### 4.2 The anchor

1. Take the published boundary: the latest published key **in physical order** (today
   `2026-02-26 midday` — it is also the last stored row, because that date is midday-only).
   In general the anchor is the physically-latest key, not the last stored row: for a complete date the
   last stored row is midday, but the physically-latest is evening.
2. Get the anchor's draw number from O if O covers it; otherwise from lotteryextreme, but only after O
   and lotteryextreme agree on numbering over an overlap of at least one full date where both are
   available. If they disagree on that overlap, `DRAW_NUMBER_UNAVAILABLE`.
3. An unlabelled one-row boundary (a date with one published row and no session label from the
   numbering source) needs the session confirmed by a labelled source; otherwise
   `DRAW_NUMBER_UNAVAILABLE`.
4. If neither route gives a verified number for the anchor, nothing is published:
   `DRAW_NUMBER_UNAVAILABLE` (run-level).
5. A published key absent from O's page: use lotteryextreme under rule 2; otherwise hold.
6. The anchor number is read live every run. Never from code or config.

### 4.3 The walk

Starting from anchor + 1, walk draw numbers upward:

- Each number must map to exactly one `(date, session)` that is physically after the previous one.
- The walk **stops** at the first number that is missing, repeated, maps out of physical order, has no
  accepted value (quarantined), or has no number (`DRAW_NUMBER_UNAVAILABLE`).
- **Only keys reached by the walk can be published.** A key reported by a source but not reached is
  held. A key reported by no source is a missing number, so the walk stops there. This closes the
  absent-from-every-source hole.

### 4.4 Cutting to whole dates, then the deferral

After the walk:

1. If the walk ends on a midday (its evening not reached), drop that whole date from this run
   (REV4 §3.1 terminal deferral, `DEFERRED`). Reason: in stored order the evening goes before the
   midday, so a later evening would be an interior insertion.
2. A date crossed by a hole is held as a unit.
3. Reorder the reached keys into stored order and append.
4. REV4's transition halt is kept: an evening for the inherited partial date `2026-02-26` is an interior
   insertion → `NON_APPEND_INSERTION_REQUIRED` (REV4 §2 option (a)).

The calendar (two sessions a day since midday began) is a second check only; a date with one session
that the numbers do not explain is held.

---

## 5. Release (rewritten around the owner's ruling)

### 5.0 The ruling (decided; not open)

Owner ruling, 2026-11-26 13:58-14:03 PST (`logs/e2e_session/OWNER_RULING_next_work_20261126.txt`):

1. **Going forward: option C.** Each new draw is graded against sealed pools first, then released after
   a fixed delay.
2. **The backlog** of draws since `2026-02-26 midday` is **development data**. It may be released once
   the scraper is built and checked.
3. **A counted test starts later**, from a date the owner picks.
4. **Nothing is released without the owner's yes for the first publication.**

REV5 §5.4's options list is removed. Its option (d) (a separate released head in the manifest) is not
needed and is dropped; the frozen schema is untouched.

### 5.1 Moving the pointer is the release (REV5 §5.1 kept)

WATCHER (`agents/watcher_agent.py:896-927`) and the optimizer gate (`window_optimizer.py:2082-2099`)
resolve the alias through the pointer and freeze it per run (P0.5 §2, items 2, 7). So once the pointer
names a version, every **new** governed run reads it. A run already in progress does not change
(P0.5 §2.1).

### 5.2 The release boundary: one run-start check for every reader (answers Q6)

A name marker enforces nothing (§1 item 7). U0 adds one check function,
`check_released(path)`, used at run start by every reader below. It refuses, with
`DATASET_NOT_RELEASED` (no values in the message), when any of these holds:

1. the real path is inside `data/dataset_staging/`, or the name contains `CONTAINS_UNSEEN`;
2. the file is in version-name form but is not in the release record (§5.4) — this catches an orphan or
   a just-linked version the pointer does not yet name;
3. **content check (the real guard):** the file holds any record whose key is **physically after** the
   release frontier in the release record. Physical order is used, so a same-date evening after a
   midday frontier counts as after (Beta Q6).

It applies to explicitly named files too. Missing or unreadable release record → refuse.

**Readers that must call it** (Beta's list, each verified):

| Reader | How it opens the dataset | Where the check goes |
|---|---|---|
| `miner/dataset_authority.py` `resolve_dataset_path` | explicit version (`:530-562`) and any path (`:564-578`) | inside the resolver, so WATCHER (`watcher_agent.py:896-927`), the optimizer gate (`window_optimizer.py:2082-2099`) and the coordinator all get it. **This is a `miner/` edit** (§14 item 6). |
| `prediction_generator.py` (Step 6) | `--lottery-history` with plain `open()` (`:943-944`, `:1028-1032`); manifest default is the bare alias (`agent_manifests/prediction.json:180`) | at argument parsing |
| `backtest_pools.py` | plain `open()` (`:27-34`) | in `load_dataset` |
| `evaluate_pools.py` | `--truth` plain `open()` (`:19`, `:55-57`) | at argument parsing |
| `draw_ingestion_daemon.py` (Chapter 13 ingestion) | any eligible file in a watch directory (`:45-52`; selection at `:327-383` per Beta, not re-read) | per file, before ingestion |
| `dataset_split.py` | always the frozen alias (`:36-42`) | no change; `G-ALIAS-FROZEN` already guards the alias |
| `scripts/verify_dataset_publication.py`, `scripts/provision_dataset_fleet.py` | read the pointer | no change: they only ever see a released version |

**The one authorised reader of unreleased draws is the grader** (§5.4). It reads the staged candidate
through its own explicit truth argument; its output is keys and hit/miss only. No other path is allowed.

Run I: if it uses an explicit version filename (staging plan §4), it keeps its own frozen identity and is
not affected [UNVERIFIED whether Run I is running].

### 5.3 No values on any output path (answers Q7)

Rule: no draw value from a fetched page, a staged file, or a dataset file appears on **any** of:
stdout, stderr, log files, structured log fields, exception messages, chained tracebacks, URLs and
redirect targets in logs, rejected date or session tokens echoed back, quarantine reports, run reports,
the request log, verifier output, test-runner failure output, and child-process output.

How:

1. All diagnostic text is built by one formatter that accepts only keys, counts, reason codes, hosts,
   paths and status numbers. Parser and transport exceptions are caught at the boundary and re-raised
   as a code with no message text from the page (`raise … from None`).
2. **Existing verifier:** U5 changes V6/V7 detail to print only `date` and `session` of each side, and
   only if each is a string of bounded length; a non-dict element prints as its type name. Today V6/V7
   print the whole manifest endpoint objects and a non-dict element whole
   (`scripts/verify_dataset_publication.py:213-233`), in default mode (`:83-91`).
3. Tests that compare records use a redacting assert helper, so a failing test prints keys, not values.

### 5.4 What must be built for option C

| Piece | Who / what | Where it is recorded |
|---|---|---|
| **Seal** | The run that produces Step 6 pools for a target draw writes a seal record **before** that draw's scheduled time: target key, pools sha256, dataset version id and sha256 used, sealed time (UTC). Proposed owner of this step: WATCHER, right after Step 6 (owner decision, §14 item 2). Nothing builds this today (Prior record, search 6). | append-only seal ledger under an ignored path in `data/` (proved with `git check-ignore`, §12) |
| **Grade** | The grader (`scripts/diagnostics/e2e_grader.py`, run as the Chapter 13 grading step) reads the sealed pools (checked by `--pools-sha256`, `:1196-1197`) and the **staged** candidate as truth, and writes hit/miss. Requires grader Q5 (grading a pool sealed on an older dataset digest; today refused as stale, `:506-508`) and Q6 (real-time cutoff) to be ruled first. | grade ledger beside the seal ledger: target key, pools sha256, truth-file sha256, hit 0/1, graded time. No value. |
| **Delay** | One number in a committed configuration file, read by the scraper. Never a code default; missing → no release. **Its length is an owner decision** (§14 item 1). | the committed config; the value used is copied into each release record |
| **Release** | `--publish` includes a new key only if: (a) it is in the owner-released backlog (§5.5), or (b) a grade record exists for it, or the owner's rule for ungraded draws allows it (§14 item 3), **and** now ≥ the key's scheduled draw time + delay. A key not yet eligible is held (`RELEASE_DELAYED`) and, being physically later, cuts the prefix there. | **release record**: an append-only list of (version id, sha256, release frontier key, delay used, time, owner-approval reference for the first publication). This is the file `check_released` reads. |
| **Draw schedule** | Scheduled draw times per session, in the committed config [UNVERIFIED values; to be taken from the procedures doc, not memory]. | config |

**Counted test:** begins at the owner's chosen date. Grades before that date are development grades and
are labelled so in the grade ledger.

### 5.5 The backlog (about 545 draws by count; grows by two a day)

Released by one owner-approved publication once U0-U6 have landed and the §3.6 dry runs are read. It is
development data, not counted. The first publication still meets `G-VERSION-ONE-CASE` if
`2026-02-26 evening` is confirmed, and so needs the owner's new-lineage decision (REV4 §2 option (a);
§14 item 5).

### 5.6 Release is not selfplay eligibility

Releasing a draw makes it readable by governed runs. Which released draws selfplay may score on is a
separate rule: selfplay never sees live outcomes and never the back draws reserved for the walk-forward
gate (`docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:24-26`). The scraper does not decide that
reservation and does not encode it. Draws inside the delay window are readable only by the grader.

### 5.7 Housekeeping (REV5 §5.2 item 5 kept)

Today's unmarked raw files holding unseen draws: renaming and retention are owner decisions.

---

## 6. Historical corrections

REV5 §6 kept unchanged (Beta Q11: no objection). Any correction is a person-made new lineage; the
pointer move for it is still a release under §5.

---

## 7. Fetching, and one rule for a failed required page (answers Q8)

Politeness defaults: REV5 §7 kept (values are owner decision 6 in REV5, carried as §14 item 8).

**Before fetching, the run writes a coverage plan:** every (source, page) unit it will fetch, each
marked **required** or **optional**, plus any **named fallback** route for a required unit, plus the
sessions that are in the future and so expected to be empty.

**The rule:** **if any required unit fails — request error, timeout, TLS failure, empty page, parse
refusal, declared-count mismatch, or a silently short page — the run stops and writes nothing except the
redacted request log and the run report.** The only exception: the plan named a fallback route for that
unit before the run started, and the fallback fully succeeds; the fallback then counts as the required
unit. Surviving keys with two votes do **not** prove the interval was covered.

An optional unit that fails withdraws its votes only.

The run report for a stopped run carries: the failure code (`SOURCE_FETCH_FAILED` or
`SOURCE_LAYOUT_CHANGED`), the unit (source, year, session), and counts. No values.

---

## 8. Modes

REV5 §8 kept (default dry run; `--stage`; `--publish`). `--publish` additionally refuses unless the
release rule (§5.4) admits every key it would write, and, for the first publication, unless the release
record carries the owner-approval reference.

---

## 9. Build

### 9.1 Units, in order

U0 release boundary (`check_released` in `utils/`, release-record reader) → U1 read-side validation →
U2 merge-and-decide (sources, §3.3, the §4 walk) → U3 durable writer (§2) → U4 scraper rewrite with
injected fetcher → U5 verifier for chained versions (§9.4) and verifier redaction (§5.3) → U6 report.
**Wiring U0 into the resolver is a `miner/` edit** (§14 item 6); wiring it into the four direct readers is
not. The option-C pieces that are not the scraper (seal step, grade step) are their own units, **C1 seal**
and **C2 grade**, after grader Q5/Q6 are ruled. Each unit lands separately, by the owner.

**Pre-publication dependency (not a 6-P2 unit):** the Finding 2 fix (§11).

### 9.2 Failure precedence (replaces REV5 §9.2)

1. current-authority validation
2. coverage: any required unit failed → stop (§7)
3. scraped-record validation
4. `CORRECTION_REQUIRED` (published-key disagreement)
5. `NON_APPEND_INSERTION_REQUIRED` (any interior sighting, including single-source)
6. the §4 walk: anchor, then cut at the first missing / repeated / quarantined / unnumbered key
7. whole-date cut and terminal deferral
8. release eligibility (§5.4): `RELEASE_DELAYED` per key, `RELEASE_NOT_AUTHORISED` for the run
9. no-change
10. publication

4 and 5 come **before** the prefix cut, so a correction or interior insertion is never hidden by a
quarantine elsewhere (Beta Q5). When 4 or 5 fires, the report still lists every quarantined and
U-conflict key (keys only). `U_INTERNAL_CONFLICT` is per key (§3.3) and is not in this list.

### 9.3 Where the authority check lives (Beta Q9)

Recommendation: REV5 option (ii) — allow the one import from `miner/dataset_authority.py`
(`resolve_pointer`, `:381-475`) and add the stricter publication checks in `utils/` on top: manifest field
types, endpoint and lineage-id validation, canonical record order and schema, predecessor evidence. U1
(reader) and U5 (verifier) both call the same `utils/` function. A parity gate checks that the
resolver's lower-level contract is a subset: every input the resolver refuses, the `utils/` check also
refuses. Owner decision (§14 item 7), because it relaxes REV4 :264.

### 9.4 The chain verifier: what it can and cannot prove (answers Q9)

**Can prove, at any version:**

- the pointer names a file whose bytes hash to the manifest sha256 (V-checks);
- the manifest's `predecessor_sha256` names a retained version file whose bytes hash to it;
- that predecessor's records are an exact record prefix of the current version;
- the lineage id is well formed and matches the current lineage.

**Cannot prove:** what any **earlier** manifest declared — its lineage id or its own predecessor — once
the pointer has moved on. Version files hold only records; filenames hold only time and a digest prefix.
Several retained files can form valid prefix chains, including orphans. So at version 3 the verifier
can prove the v3→v2 link, and can check that v2→v1 is **consistent** (some v1 file is a prefix of v2),
but not that v2 **declared** v1.

**What REV6 does:** U5 claims the direct link only. A full-chain claim needs retained manifest evidence
for each link: proposed, a copy of each manifest written at publication to an append-only manifest log
under an ignored `data/` path (never beside the dataset, schema §3, §5). Even that is a record, not
tamper-proof evidence. Whether to keep it is an owner decision (§14 item 9).

**A0/A1:** A1 (alias sha equals the current version, `verify_dataset_publication.py:247-250`) runs only
when the current version **is** the known L001 bootstrap, checked by comparing its sha256 to the
original L001 digest read from the release record's first entry — not by trusting `L001` plus a null
predecessor in the current manifest. On later versions, a separate check confirms the alias still equals
that original digest (alias preserved). M- and F-checks are kept beside V0-V7.

### 9.5 Publication root, running trees

REV5 §9.5 kept.

### 9.6 Gates and mutants

Every REV4 and REV5 gate and mutant is kept, except that REV5's `G-DRAW-NUMBER-*` gates are restated
against §4. **Added or restated:**

| Gate | Passes when |
|---|---|
| `G-PHYSICAL-ORDER-WALK` | two complete days numbered 10-13, stored 11,10,13,12: append accepted |
| `G-ANCHOR-PHYSICAL` | the anchor is the physically-latest key, not the last stored row |
| `G-ABSENT-EVERYWHERE` | an evening that no source reports, then a later complete day: walk stops at the missing number; nothing past it published; when the evening later appears it is an append, not an insertion |
| `G-SAME-DATE-QUARANTINE` | each session in turn quarantined on one date: the date is held whole |
| `G-NUMBER-UNAVAILABLE` | no verified anchor number → nothing published |
| `G-O-X-OVERLAP` | O and lotteryextreme disagree on overlap numbering → `DRAW_NUMBER_UNAVAILABLE` |
| `G-U-SPLIT-KEY-ONLY` | U sub-sources split on a new key: U abstains; N+O agreement still accepts; no global halt |
| `G-PRECEDENCE-PAIRS` | correction + quarantine; insertion + quarantine; U split + published-key mismatch: each returns the halt, and the report lists the other keys |
| `G-SINGLE-SOURCE-INTERIOR` | one source sights an interior key → `NON_APPEND_INSERTION_REQUIRED` |
| `G-REQUIRED-UNIT-FAIL` | one required page fails while others return plausible rows → nothing written |
| `G-OPTIONAL-UNIT-FAIL` | an optional page fails → votes withdrawn, run continues |
| `G-FALLBACK-PROVED` | an unsupported O range with a pre-named fallback that succeeds → continues |
| `G-SHORT-PAGE` | a silently truncated page (count below declared) → stop |
| `G-FUTURE-SESSION` | a session not yet drawn is not a failure |
| `G-RELEASE-BOUNDARY` | `check_released` refuses: a staged path, a marked name, an unreleased version-form file, and an arbitrary path holding a post-frontier key, each named explicitly, through the resolver and each of the four direct readers |
| `G-RELEASE-PHYSICAL` | frontier at a midday; a file holding that date's evening is refused |
| `G-RELEASE-DELAY` | a graded key before the delay is held; after it, released; missing delay config → refused |
| `G-NO-VALUE-ALL-SURFACES` | a synthetic marker value: positive controls show each surface is captured (stdout, stderr, log file, child process, test-runner failure output); negative cases — malformed row, malformed manifest, transport exception carrying the marker, verifier V6/V7 failure — never show it |
| `G-VERIFIER-DIRECT-LINK` | v3 with a valid v3→v2 link passes; v3 whose predecessor is not a prefix fails; wrong lineage id fails |
| `G-VERIFIER-FULL-CHAIN` (only if the manifest log is approved) | a v2→v1 link that is broken in the log fails |
| `G-A1-BOOTSTRAP-ONLY` | a valid successor passes; a successor whose alias changed fails the preservation check |
| `G-STAGING-IGNORED` | every artifact the suite emits (all formats) is ignored by the real `.gitignore` (`git check-ignore`), and `git status --porcelain` is unchanged over the whole tree |
| `G-NO-NETWORK-TRIPS` | an unexpected socket call trips the guard before any contact |

**Added mutants (each must turn its named gate red):**

1. require all three sources; 2. discard a U disagreement and accept anyway; 3. accept two agreeing
sources despite a third dissenting (`G-U-SPLIT-KEY-ONLY`, `G-TWO-SOURCE-ACCEPT`);
4. walk in stored order; 5. anchor on the last stored row; 6. prefer lotteryextreme over an available O;
7. accept a missing number (`G-PHYSICAL-ORDER-WALK`, `G-ANCHOR-PHYSICAL`, `G-O-X-OVERLAP`,
`G-NUMBER-UNAVAILABLE`);
8. move the prefix cut ahead of the interior halt; 9. omit a key from every source and still publish;
10. publish after one required page failure (`G-PRECEDENCE-PAIRS`, `G-ABSENT-EVERYWHERE`,
`G-REQUIRED-UNIT-FAIL`);
11. skip the release check; 12. compare the frontier in stored order; 13. accept a marked file named
explicitly (`G-RELEASE-*`);
14. ignore `Retry-After`; 15. exceed the request cap; 16. fetch a disallowed path; 17. drop the timeout;
18. trust a wrong declared count; 19. let a parser exception message through each surface
(`G-POLITE`, `G-SHORT-PAGE`, `G-NO-VALUE-ALL-SURFACES`);
20. enforce alias equality on a successor; 21. skip the predecessor-prefix check; 22. skip the lineage
check; 23. drop one shared validation predicate (`G-A1-BOOTSTRAP-ONLY`, `G-VERIFIER-DIRECT-LINK`,
`G-AUTH-PARITY`);
24. allow an unexpected socket (`G-NO-NETWORK-TRIPS`).

Each gate records its expected failure: the key affected, the refusal code, and the artifact state.

### 9.7 Fresh-copy proof (REV5 §9.7, extended for Q10)

Kept, plus: for each unit, name the candidate tree, list which gates exist at that commit and which are
pending for later units, and tie the file hashes and before/after `git status --porcelain` to that same
candidate. The complete gate and mutant matrix is required at U6. Whole-tree cleanliness is checked by
`G-STAGING-IGNORED`; gate 22 cannot do it (it only sees `.py`).

---

## 10. The runner question (answers Finding 1, last part)

**The record:** `docs/TEAM_ALPHA_APPEND_ONLY_SIMPLIFICATION.md:115-124` says `run_daily3scraper.py` is a
governed **6-P2** deliverable "with the twelve acceptance requirements, including the timer-versus-daemon
declaration". REV5 §10 put scheduling into 6-P3. REV4 §10 (`:272-280`) already called the service
"separate work, NOT here", but REV4 was never reviewed, so it does not override the ruling.

**What REV6 does:**

- The rewritten scraper command (U4) **is** the governed runner. It is reviewed, gated, and declares its
  shape: **one-shot (`Type=oneshot`) plus a `.timer`, never `Restart=always`** (REV4 §10;
  `docs/TFM_PROJECT_FACTS_SKILL.md:621-623`). U4 includes the unit and timer files as **reviewed text,
  not installed**.
- Installing and enabling them stays an owner step after the first controlled publication (REV4 §10
  order, kept).
- **6-P3** keeps only the WATCHER hook (notifications, chaining reprovisioning, the kill switch, the
  Chapter 13 ingestion re-point; REV5 §10 items 6-9).

**Why this still needs the owner:** the twelve requirements are not in the repository (Prior record,
search 4). Alpha cannot show all twelve are met. Either the owner or Beta supplies the text and U4 is
checked against it, or the owner rules that REV6 §10 replaces it. Also: the record names the file
`run_daily3scraper.py`; REV5 rewrites `daily3_scraper.py`. Which name is an owner choice (§14 items
10-11).

---

## 11. Beta Finding 2 — pointer snapshot mixing (separate item)

**Verified by synthetic probe** (`probe/probe_pointer_swap.py`, output `probe/probe_output.txt`,
synthetic values only, scratch root under `rev6/probe/scratch_root/`, not `/tmp`):

- Control: no swap → dataset digest and manifest digest both from v1.
- Swap after the pointer is parsed (`read_pointer_manifest`, `miner/dataset_authority.py:337-338`) and
  before it is hashed again by path (`manifest_sha256=sha256_file(pointer_path)`, `:469`) → **dataset
  digest of v1, manifest digest of v2**, while `predecessor_sha256` and the other fields still come from
  v1's manifest. That mixed pair goes into run provenance (`run_provenance_record`, `:1166-1185`).
- The dataset itself stayed pinned to v1. The harm is a provenance record that names a manifest the run
  did not use.
- A related case seen in the same probe: an explicit version-form file gets `manifest_sha256` of whatever
  pointer sits beside it (`:549-550`), which may name a different version.

**Placement: its own fix, not a 6-P2 unit.** It is pre-existing code in `miner/` (owner hand-landed), on
the run-start launch path, which is a before-commit Beta review class (CLAUDE.md, Beta reviews). Fix
shape: read the pointer bytes once, parse and hash those same bytes. Gate: a reader with a forced writer
swap between parse and hash returns a consistent pair. **It must land before the first publication moves
the pointer**, because that is when a swap first becomes possible.

---

## 12. Beta Finding 3 — staging formats and the clean tree

**Verified** (`git check-ignore -v --no-index`, worktree at `95fa8fa`):

| Path | Ignored by |
|---|---|
| `data/dataset_staging/x_CONTAINS_UNSEEN.json` | `.gitignore:41` (`*.json`) |
| `data/dataset_staging/x_CONTAINS_UNSEEN.html` | **not ignored** |
| `data/dataset_staging/raw/n_2026_CONTAINS_UNSEEN.html` | **not ignored** |
| `data/dataset_staging/x.txt` | **not ignored** |
| `data/dataset_staging/run.log` | `.gitignore:11` (`*.log`) |
| `logs/scraper/run.log` | `.gitignore:85` (`logs/`) |

An HTML or text capture there would dirty the tree and block certification
(`utils/run_finalizer.py:1589-1596`).

**Rule:** U4 adds one `.gitignore` line for `data/dataset_staging/` (and the C1/C2 ledger directory),
and `G-STAGING-IGNORED` proves every emitted format is ignored with the real rules. Raw captures may stay
HTML. The `.gitignore` edit lands with U4, by the owner.

---

## 13. Out of scope, report, VIR

Out of scope: REV5 §12 kept, minus "the release rule itself" (now decided), plus: the Finding 2 fix (own
item), the C1 seal and C2 grade units (own units, after grader Q5/Q6).

Report: REV5 §13, plus the §3.6 dry-run reports, the release record after the first publication, and the
§9.7 per-unit gate list.

VIR: REV5 block kept. Updates: code facts from `95fa8fa`; probe results from `probe/probe_output.txt`;
unavailable surfaces add the twelve runner requirements (not in the repo), draw schedule times, and the
deployment settings of the Chapter 13 watch directory.

---

## 14. Open decisions for the owner

1. How long the release delay is (§5.4).
2. Who seals the pools before each draw — proposal: WATCHER, right after Step 6 (§5.4).
3. What happens to a new draw that has no sealed pool: release after the delay anyway, or hold (§5.4).
4. Whether the source evidence from the §3.6 dry runs is enough to count N, U and O as independent (§3.6).
5. Publication one: if `2026-02-26 evening` is confirmed, approve the new lineage and its first release (§5.5).
6. Whether the release check may be added inside `miner/dataset_authority.py`, so every governed run gets it (§5.2).
7. Whether the scraper may import the checker from `miner/` (REV5 option (ii)) (§9.3).
8. Fetch politeness numbers: request gap, cap, retries, timeout (§7).
9. Whether to keep a log of every manifest, so the full chain can be checked later (§9.4).
10. Whether the rewritten scraper counts as the governed runner from the earlier ruling, or that ruling's twelve requirements must be found and checked first (§10).
11. The runner's file name: `run_daily3scraper.py` or `daily3_scraper.py` (§10).
12. When to schedule the Finding 2 fix, which must land before the first publication (§11).
13. Ruling on grader Q5 and Q6, which option C needs (§5.4).
14. The start date of the counted test (§5.0).
15. Renaming and keeping today's unmarked raw files that hold unseen draws (§5.7).
16. Whether to send REV6 to Beta, and whether it replaces REV4 in `docs/`.
