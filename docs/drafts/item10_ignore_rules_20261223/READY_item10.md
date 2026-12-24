# READY: M1 item 10, ignore rules (task s640a, 2026-12-23)

Base: aafa0c09e7b9eacc56762ff55225ef9f1540bbb7 (first command `git rev-parse --short HEAD` printed `aafa0c0`, equal to BASE_SHA)
Main at launch: aafa0c0 (the same commit)
Proof and scratch folders: `~/s640a_scratch/` (the base, package, apply-check and status-check trees, logs, run outputs). Proof run in this agent's worktree `/home/michael/.local/state/api-agents/worktrees/20261223-112255-s640a`. Both are removed at landing.
Nothing here measures hit rate. No commit, push, branch, ssh, network, relay or pipeline run. No dataset, pointer or draw file was opened, and nothing under `logs/`, `data/` or `predictions/` of the main tree was read.

## Prior record

### Searches run (from the worktree root at aafa0c0, `/bin/grep` so ignored files are not skipped)

1. `/bin/grep -rlE -i 'gitignore|dataset_staging|scraper_6p2\.json|outcome_known.*ignore|ignore (rule|line)'` over:
   `docs/PROJECT_FILE_CATALOG.md` (1 file), `docs/TB_RULING_*` (2), `docs/TB_RULING_REQUEST_*` (0), `docs/PROPOSAL_*` (2),
   `docs/CHAPTER_*` (27), `docs/*_AUDIT.md` (14), `docs/TODO_CONSOLIDATED.md` (1), `docs/BACKLOG.md` (1), `docs/LEADS.md` (0),
   `docs/exchange/` (33).
2. A narrower search over the same files except `docs/exchange/`, for `dataset_staging|predictions/ and ignor|outcome_known and ignor|.part and ignor|scraper_6p2`.
   The only hits were the Chapter 7 / Chapter 14 audit lines that name `predictions/` as a gitignored host folder (`docs/CHAPTER_7_AUDIT.md:345`,
   `docs/CHAPTER_7_PREDICTION_GENERATOR.md:1558`, `:1627`). They record where Step 6 writes. They decide nothing about ignore rules.
3. `/bin/grep -rn -i 'gitignore'` over `docs/TODO_CONSOLIDATED.md`, `docs/*HANDOFF*`, `docs/drafts/*20261222*` and the tracked `docs/`, filtered for
   `12-22|refus|proof`. The aim was to find the owner's 12-22 refusal.
4. `docs/exchange/`: `/bin/grep -n -i 'gitignore|check-ignore|dataset_staging|scraper_6p2.json'` over the X-6P2-SCRAPER files (R1 to R3, both directions).
5. `git log -- .gitignore` (last change `bad7b4d`, 2026-12-19, row B172).
6. Code read, by line range: `scripts/stage_release.py:75-135`, `:185-215`, `:252-259`, `:300-370`; `pool_contract.py:160-170`, `:380-382`, `:433-435`, `:517-520`, `:742-744`;
   `agents/watcher_loop.py:51-53`, `:155-180`, `:247-264`, `:1515-1530`; `miner/dataset_authority.py:70-106`, `:1545-1566`; `chapter_13_diagnostics.py:64-75`;
   `prediction_generator.py:1265-1345`; `scripts/owner_land.py:81-102`, `:238-312`, `:505-550`, `:690-715`; `scripts/gate12_parity_gate.py` (GOVERNED_FILES only);
   `tests/test_gate12_cleantree_admission.py:935-962`; `tests/test_s172_d6_1_flush_durability.py:1240-1250`.

### Documents found that decide, schedule or record the subject

| Subject | Where | What it records |
|---|---|---|
| The to-do row for the ignore rules | `docs/TODO_CONSOLIDATED.md:178` (s628a cited `:176` on `eb11b1b`; two rows above it were added since) | "`.gitignore` lines for `predictions/outcome_known.jsonl` and its `.lock`", status "OWNER by hand", K3's `release_record.jsonl`, `*.intake.lock` and `stage_release.lock` also not ignored |
| Where the row came from | `docs/drafts/grading_v1/READY_OUTCOME_K125_20261130.md:172`; `docs/drafts/grading_v1/READY_K3_20261130.md:243` | The `.jsonl` and `.lock` files are not ignored |
| The scraper brief's requirement | REV9 section 5.4.8 row 5 and section 12 (`REV9:3058`, `:3048`). REV9 is not in the repository; this cites it through s628a (`ITEM10_ignore_rules.md`, top and §7) and through the tracked `docs/drafts/u2_draw_source_20261221/U4_CHECKLIST_LINES.md:12` (line U4-2): "The config file named in REV9 (`configs/scraper_6p2.json`) is ignored by `*.json` and needs a `!` line to be tracked (REV9:3058)" | The ignore lines go in before any fetch; the settings file needs a `!` line |
| Beta's finding on the staging path | `docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md:107` (finding 3) | A raw HTML capture under the staging path is not ignored and would dirty the tree. Beta asks for "a staging-specific ignore rule" proved "with the real ignore rules". The `data/dataset_staging/` line and `CHECK_IGNORE_item10.txt` answer it |
| The owner's 12-22 refusal of an unproved `.gitignore` change | **Not found in the tracked record.** Searches 1 and 3 found no tracked line that records it. It is quoted only in the advisor's ruling in this brief ("which is why he refused the 12-22 change that had no proof"). The ruling file under `logs/e2e_session/` was not opened, as the brief says. If the refusal needs a tracked line, the lead adds it | |
| The advisor's ruling for this package | This brief (2026-12-23 10:48 AM, under the owner's delegation) | A normal docs-and-config package with its proof, not a hand edit, landed before any fetch |
| `.gitignore` history that matters here | `docs/PROJECT_FILE_CATALOG.md:815-825` (§4.8); `docs/TODO_CONSOLIDATED.md:798`; `docs/BACKLOG.md:197-198` | A trailing `#` on a `.gitignore` line is part of the pattern (so `.gitignore:42` is dead). The new block puts every comment on its own line |
| s628a's page (input) | `~/s640a_inputs/ITEM10_ignore_rules.md`, `PRIOR_RECORD_s628a.md` (both passed `SHA256SUMS_lead`) | The four lines, where they go, what each covers |

### Labels

| Item this package raises | Label |
|---|---|
| Ignore lines for staging, seal and release files; the `!` line for the scraper settings file | ALREADY RECORDED (to-do `:178`; U4-2; Beta X-6P2-SCRAPER R1 finding 3) |
| The `/.daily3*.part` line | ALREADY RECORDED (s628a, NEW there; still in no tracked document before this package) |
| The to-do row marked done | NEW (this package) |
| The loop's half-written pointer copy is not covered (limit L2 below) | ALREADY RECORDED (s628a §7.2); still open |
| The two-hourly backup may skip `predictions/` (limit L3) | ALREADY RECORDED (s628a §7.3); still open |
| `stage_release.py` v1 refuses the repository root, so `.daily3*.part` and `predictions/` cannot appear at the root through it today (check 2c) | NEW (a reading; changes no ruling) |
| Two proof files blocked for this session (`test_beta_relay.py`, `test_gemini_relay.py`) | NEW |
| CHANGES A RULING | none |

### Not searched

VM101's live main tree (beyond `owner_land.py` and the code above, which were read in this worktree), SER8, the Zeus host, the rigs, the private
repository, the ser8 archives, project files outside the repository, the REV9 and REV10b briefs, the ruling file `OWNER_RULING_four_track_lanes_20261209.txt`,
and `docs/exchange/sync/`.

## 1. The package

`package_item10.diff`: two files. It applies with `git apply` to a clean tree of `aafa0c0`, and the result is byte-identical to the scratch package tree (`cmp`).

- `.gitignore`: 7 lines added at the end, after line 193 (`!configs/walk_forward_gate.json`). No existing line moves. These are s628a's lines word for word:
  ```
  (blank)
  # [scraper, owner by hand] unreleased draws, and the seal and release records. Run-local; never committed.
  data/dataset_staging/            <- line 196
  /predictions/                    <- line 197
  /.daily3*.part                   <- line 198
  # [scraper] the scraper's settings file IS committed (line 41 hides every .json)
  !/configs/scraper_6p2.json       <- line 200
  ```
- `docs/TODO_CONSOLIDATED.md:178`: the ignore-rules row is marked "DONE this commit (2026-12-23 …)", and its old status is kept after "Was:". Before and after: `todo_row.txt`.

## 2. Checking s628a's page before use

a. **Each line against its writer.**
   - `/predictions/`: `scripts/stage_release.py:85-89` (outcome log, grades, release record, notices, stage lock, all `predictions/…` under the stream root);
     `pool_contract.py:382` (`<file>.lock`), `:435` (`sealed_pools.receipts.jsonl`), `:519-520` (`owner_notices.jsonl`), `:744` (`<log>.intake` + `.lock`);
     `chapter_13_diagnostics.py:71-75` (default ledger, grades and known log `predictions/…`, relative to the working folder, which is the repository root).
     `stage_release._write_new_file` and `_replace_file` (`:192-215`) write their `.part` beside the final file, so one inside `predictions/` is covered by this line.
   - `/.daily3*.part`: `scripts/stage_release.py:195`, `:210` write `.<final name>.<pid>.part` beside the final file. The final files at the stream root are
     `daily3-<version>.json` (`:351`), `daily3_candidate.json` (`:364`) and `daily3_current.json` (`:586`, `POINTER_MANIFEST_NAME`, `miner/dataset_authority.py:70`).
     All three start with `daily3`, so all three `.part` forms match. Shown in `CHECK_IGNORE_item10.txt`, including `.daily3_current.json.4242.part`, a case s628a did not show.
   - `data/dataset_staging/`: no code writes there yet (`git grep dataset_staging` outside `docs/` has no hits). The folder is fixed by the brief (s628a §2). The pattern
     has a slash in the middle, so git anchors it to the root, the same as `/data/dataset_staging/`.
   - `!/configs/scraper_6p2.json`: no file yet (U4 builds it).
b. **Writers missed?** Searched for every path the release, staging, seal and notice code writes, by `.lock` and `*_NAME = "….jsonl|.txt|.lock"` constants and by
   `predictions/` across the tracked `*.py` and `*.sh` files. One writer under the root is **not** covered, the same one s628a found:
   `agents/watcher_loop.py:1522-1524` with `:176` writes `loop_snapshot_<cycle>.json` beside the watched pointer through a temp `.loop_snapshot_<cycle>.json.tmp.<pid>`.
   The `.json` is hidden by line 41. The temp is not (limit L2). The run provenance temp `dataset_provenance/<label>.json.tmp` (`miner/dataset_authority.py:1559`) is a
   run record, not draw, seal or notice data, and was not checked further. Other `predictions/` writers (Step 6 `next_draw_prediction.json` and `history/`,
   `prediction_generator.py:1270-1280`) write `.json`, which is already ignored. `/predictions/` adds their non-JSON neighbours, and none of them is tracked.
c. **A reading that changes when the lines matter.** `stage_release.guard_root` (`scripts/stage_release.py:129-130`) refuses the repository root and anything above it
   ("v1 runs practice streams only"). Through `stage_release.py` v1, `predictions/` and `.daily3*.part` therefore never appear at the repository root today. The
   repository-root forms come from `chapter_13_diagnostics.py`'s default paths and from the real (6-P2) release when it is built. The lines are ahead of their
   writers, which is what the brief asks ("before any fetch").
d. **Hides a tracked file?** `git ls-files -i -c --exclude=<line>` at `aafa0c0`: `data/dataset_staging/` 0, `/predictions/` 0, `/.daily3*.part` 0 (control `*.py`: 1348).
   `git ls-files -i -c --exclude-standard` lists 117 files in the base worktree and 117 in the package tree, and the two lists are byte-identical. The package hides no tracked file.
e. **Does `!/configs/scraper_6p2.json` work after line 41's `*.json`?** Yes. No earlier line ignores `configs/` as a folder, and a parent folder that is ignored is the
   one case a `!` line cannot undo. `git check-ignore --no-index -v` gives `.gitignore:200:!/configs/scraper_6p2.json` (not ignored).
   `git add --dry-run -- configs/scraper_6p2.json` adds it without `-f`. The control `configs/other_new.json` stays on `:41 *.json`.

Verdict on s628a's page: the four lines are right for the writers they name. The line numbers in its §5 (196, 197, 198, 200) hold at `aafa0c0`. Its to-do line number (`:176`) is now `:178`.

## 3. The `git check-ignore` evidence

Full output, both trees: `CHECK_IGNORE_item10.txt`. These are the trees built as the brief says: `git archive aafa0c0 | tar -x`, then `git init -q`. Their index was filled with exactly
HEAD's tracked list (4435 entries, `cmp` equal to `git ls-files`). No commit was made.

| Kind | Sample | NEW result |
|---|---|---|
| fetched page | `data/dataset_staging/raw/n_2026_page.html` | `.gitignore:196:data/dataset_staging/` |
| staged dataset / records | `data/dataset_staging/run_report.txt`, `…/disagreements/2026-12-24_midday.jsonl`, `…/approvals/first_release.txt` | `:196` |
| half-written `.part` | `.daily3-20261224T…Z-0123456789ab.json.4242.part`, `.daily3_candidate.json.4242.part`, `.daily3_current.json.4242.part` | `:198:/.daily3*.part` |
| sealed pool | `predictions/sealed_pools.jsonl` | `:197:/predictions/` |
| receipt | `predictions/sealed_pools.receipts.jsonl` | `:197` |
| outcome log | `predictions/outcome_known.jsonl` | `:197` |
| release record | `predictions/release_record.jsonl` | `:197` |
| notice | `predictions/owner_notices.jsonl` | `:197` |
| lock files | `predictions/sealed_pools.jsonl.lock`, `outcome_known.jsonl.lock`, `outcome_known.jsonl.intake.lock`, `owner_notices.jsonl.lock`, `stage_release.lock` | `:197` |
| grades | `predictions/pool_grades.jsonl` | `:197` |
| scraper settings | `configs/scraper_6p2.json` | `:200:!/configs/scraper_6p2.json`, **not ignored** |

In BASE all 19 samples in the first rows print `::` (not ignored), and `configs/scraper_6p2.json` prints `.gitignore:41:*.json` (hidden).

`git status --porcelain` in the package tree shows only `AM .gitignore` and `AM docs/TODO_CONSOLIDATED.md` beyond the index's own entries. After every sample path is
created as a real file, it adds only `?? configs/scraper_6p2.json` (wanted), the control `?? sub/` and the known gap `?? .loop_snapshot_c0001.json.tmp.4242`.

The owner's one-command check after landing (from s628a §5, still correct at `aafa0c0` + package):
`git check-ignore --no-index -v data/dataset_staging/raw/a.html predictions/sealed_pools.jsonl .daily3_candidate.json.1.part configs/scraper_6p2.json`
prints four lines, ending in `.gitignore:196:…`, `:197:…`, `:198:…` and `:200:!/configs/scraper_6p2.json`.

## 4. Proof

The list and how it was built: `PROOF_LIST_item10.md`. The results, one line per file (exit code, seconds, whether the tree's `git status --porcelain --ignored` changed,
file, command): `RESULTS_item10.tsv`.

41 files were run, one at a time, in this agent's worktree (HEAD `aafa0c0`, package applied as uncommitted changes), with `~/venvs/torch`,
`CUDA_VISIBLE_DEVICES=''` and `PYTHONDONTWRITEBYTECODE=1`. The whole first pass took about 50 minutes. The walk-forward self-test took 1517 s of that.

**38 of 41 exit 0.** Four files refused my first choice of `--out` folder in the first pass (exit 1 in 0 s, before any test): `test_ll6_inference_bundle.py` and
`test_ll8_attribution_cycle.py` want it under `<tree>/data/`, and `test_s81b_stale_chunk_off.py` and `test_step3_stale_chunk_repro.py` want it under `<tree>/logs/`.
I reran them alone, on a clean tree, with `--out` under `data/` for the first two and the default for the other two. All four passed: LL-6 green; LL-8 32/32 gates and
27/27 mutants; s81b 29/29 gates and 19/19 mutants; step3 15/15. Both runs are in `RESULTS_item10.tsv`.

**The three that are not zero, each also run on a tree of `aafa0c0` (the package reversed in the same worktree, `git apply -R`):**

| File | NEW | BASE | Same? |
|---|---|---|---|
| `tests/test_gate12_cleantree_admission.py` | exit 1, 30/31: only **W-NO-WEAKENING** red | exit 0, 31/31 | **No. Caused by the package, and expected while it is uncommitted.** The gate (`:938-957`) requires `.gitignore` to be byte-identical to `HEAD:.gitignore`, and requires that none of `*.stale_*`, `*.db-shm`, `*.db-wal`, `*.pregate12*` appear in it. Uncommitted, the first half fails. Once committed, the file equals HEAD, and the new block contains none of the four patterns (checked: all four absent). So it goes green at landing. s628a predicted this (§6). The commit could not be made here (L1), so this is shown by reading |
| `tests/test_registry_ll_register.py` | exit 1: 1 failed, 8 passed: `test_ll_argv_behaviour` "[A-LL-ARGV] agent_manifests/reinforcement.json at HEAD differs from the owner command's output plus the W3 (2b03fe8) additions" | exit 1, the same test, the same `E` lines (`diff` empty) | **Yes, the same.** It predates the package and does not involve `.gitignore` |
| `scripts/todo_landing_check.py` | exit 1: `FAIL C2 line 434: row says 'this commit' but was not changed by this landing`; plus `NOTE C2 line 178: row says 'this commit': hash to fill in after landing` | exit 1, the same `FAIL C2 line 434` | **The FAIL is the same** (row B166, landed as `aafa0c0`, still says "this commit"; see Stopped on 2). The NOTE on `:178` is this package's row, and it is the expected note for "DONE this commit" |

Also compared, although it exits 0: `tests/attack_s95x/probe_s95x.py` prints the same `SUMMARY` line in BASE and NEW (`diff` empty).

**Files left in the tree by runs:** the walk-forward self-test (`data/e2e_wf_selftest_…`, by design), ll6/ll8 (their `--out` under `data/`; ll8 also `data/e2e_grader_selftest/`),
s81b, step3 and `test_step6_open_items_h2_s5_a6.py` (`logs/…`, ignored), `test_practice_streams.py` (`__pycache__/`, ignored). Each was each suite's own output. I removed
each by exact path, and after the reruns `git status --porcelain --ignored` showed only the two package files. The files that ran after the self-test in the first pass
(rows 25-41) ran with its `data/` folder present. Of those, the two that were not zero were rerun on a clean tree with the same result.

## 5. Landing

Paths (`landing_paths.txt`, 10 paths): `.gitignore`, `docs/TODO_CONSOLIDATED.md`, and the eight files in `docs/drafts/item10_ignore_rules_20261223/`.

**`scripts/owner_land.py` takes `.gitignore`. This is by reading; it was not run.** `.gitignore` is not in `GOVERNED_FILES` (read from `scripts/gate12_parity_gate.py`:
the ten files are `adaptive_thresholds.py`, `execution_set.py`, `hybrid_strategy.py`, the five `miner/*` files, `prng_registry.py` and `sieve_gpu_worker.py`). It is not in
`HAND_LANDED_FILES` (`agents/watcher_agent.py`, `gate12_launch.sh`, `scripts/gate12_parity_gate.py`, `scripts/owner_land.py:86`) and not under `HAND_LANDED_DIRS`
(`miner/`, `agent_manifests/`, `:87`). `safe_rel` (`:242-249`) accepts `.gitignore` (only `.git` as the first part is refused). The staging name `item10-land-20261223`
matches `THREAD_RE` (`:102`). Worktree mode copies each path from `~/tfm_worktrees/item10-land-20261223/` and stages it with plain `git add -- <path>` (`:708`). None of
the ten paths is ignored, so plain `add` works.

The lead creates `~/tfm_worktrees/item10-land-20261223/` holding the ten files (aafa0c0 + `package_item10.diff` + this folder), then the owner runs:

```
cd /home/michael/distributed_prng_analysis && python3 /home/michael/distributed_prng_analysis/scripts/owner_land.py --worktree item10-land-20261223 .gitignore docs/TODO_CONSOLIDATED.md docs/drafts/item10_ignore_rules_20261223/package_item10.diff docs/drafts/item10_ignore_rules_20261223/READY_item10.md docs/drafts/item10_ignore_rules_20261223/PROOF_LIST_item10.md docs/drafts/item10_ignore_rules_20261223/RESULTS_item10.tsv docs/drafts/item10_ignore_rules_20261223/CHECK_IGNORE_item10.txt docs/drafts/item10_ignore_rules_20261223/landing_paths.txt docs/drafts/item10_ignore_rules_20261223/todo_row.txt docs/drafts/item10_ignore_rules_20261223/SHA256SUMS -m "M1 item 10: .gitignore block for dataset staging, predictions/ (seal, receipt, grade, known log, release record, notices, locks) and half-written daily3 .part files; scraper settings file tracked; to-do row done; record docs/drafts/item10_ignore_rules_20261223/READY_item10.md"
```

Then dual-push as usual (`git push origin main && git push public main`). Per the ruling, it lands before any fetch.

## Stopped on

1. **Two proof files not run, because auto mode blocks them for this session**: `tests/test_beta_relay.py` and `tests/test_gemini_relay.py` (any command containing
   `beta_relay` / `gemini_relay` is denied). Both write their own fixture `.gitignore` and never read the repository's, so by reading the package cannot change their
   result. The lead or owner runs them before landing (commands in `PROOF_LIST_item10.md`).
2. **`scripts/todo_landing_check.py` reds at base and with this package, on row B166** (`docs/TODO_CONSOLIDATED.md:434`, landed as `aafa0c0`). That row still says
   "DONE this commit". The fix is to put `aafa0c0` in place of "this commit" on that row (the row itself asks for a follow-up on `_D4_THIS_COMMIT`, READY_s550a "Stopped on" 2).
   That edit is outside this package's scope (the brief limits the diff to `.gitignore` and the ignore-rules row), so it is not in the package. The lead decides whether
   it goes in this landing or the next. `scripts/owner_land.py` does not run this check (no reference to `todo_landing_check` in it).
3. After landing, this package's own row (`:178`) says "DONE this commit". By the same rule, the next landing replaces it with the landing hash.

## Limits

- **L1.** No commit could be made (auto mode denies it, even in a scratch tree). So the "after commit" state of `tests/test_gate12_cleantree_admission.py`'s W-NO-WEAKENING
  gate is shown by reading, not by a run (section 4).
- **L2.** Not covered: the loop's temp copy of the pointer, `.loop_snapshot_<cycle>.json.tmp.<pid>` (`agents/watcher_loop.py:176`, `:1523`), when the watched pointer sits at the
  repository root. It holds a version name, not a draw (s628a §7.2). The package keeps s628a's four lines unchanged, as the ruling says. A later line such as
  `/.loop_snapshot_*.json.tmp.*` would cover it and is the owner's call.
- **L3.** Whether the two-hourly backup copies `predictions/` once it is ignored was not checked. The backup script is not in the repository (s628a §7.3; row B139).
- **L4.** `!/configs/scraper_6p2.json` does nothing until U4 builds the file under that name. If U4 picks another name, the line needs one more edit.
- **L5.** `.daily3*.part` and `predictions/` are anchored to the repository root. A practice stream root elsewhere is not covered by these lines and need not be (it is not in the repository).
- **L6.** The sample file names under `data/dataset_staging/` are made up from the brief (as in s628a). The folder line covers any name.
- **L7.** Another agent (`claude -p`) started on VM101 at about 11:36, while this proof was running. Under the VM101 rule (CLAUDE.md §3a) only one agent runs during a
  proof. That launch was not this session's, and this session did not touch it. Free memory before the proof: 17 GB available of 21 GB (`free -g`, 11:27).
