SET READY ON b11ce2f: yes

# READY: M1 item 10 landing set, ignore rules, brought onto main `b11ce2f` (task s658a, 2026-12-23)

Base: b11ce2fe94b8600aea210cd11ca3e2908b751b8a (first command `git rev-parse --short HEAD` printed `b11ce2f`, equal to BASE_SHA)
Main at launch: b11ce2f (the same commit). The package was built by s640a on aafa0c09e7b9eacc56762ff55225ef9f1540bbb7; this agent wrote none of it.
Proof and scratch folders: `~/s658a_scratch/` (trees `base`, `pkg` (first try, see Limits L5), `base2`, `pkg2`, `pkg3`, run logs, `deliver/`), and this agent's
worktree `/home/michael/.local/state/api-agents/worktrees/20261223-125357-s658a` (the proof ran there). Both are removed at landing.
Nothing here measures hit rate. No commit, push or branch in the repository (one local commit inside each scratch tree, as the brief allows). No ssh,
network, relay or pipeline run. No dataset, pointer or draw file was opened, and nothing under `logs/`, `data/` or `predictions/` of the main tree was read.

## Prior record

**Searches run** (from the worktree root at `b11ce2f`, `/bin/grep` so ignored files are not skipped):

1. Everything older than `aafa0c0` was searched by s640a over the full required scope (catalog, `TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`,
   `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange/`): `docs/drafts/item10_ignore_rules_20261223/READY_item10.md`,
   "Prior record". That search stands; this set lands it.
2. What the new base adds: `git diff aafa0c0 b11ce2f -- docs/ | /bin/grep -nEi '^\+.*(gitignore|dataset_staging|scraper_6p2|item 10|ignore rule)'`. Two hits, both
   read in context. Row B166 says "owner 2026-12-22 1:40 PM item 10", which is a different item 10 (a numbered owner answer about Step 1). The other is row B172's
   existing record of the d7b landing, which names `.gitignore` and appears as context inside the notice writer's `todo_edit.diff`. Neither decides,
   authorises or schedules these ignore rules.

**Documents that already record the subject:** `docs/TODO_CONSOLIDATED.md:178` on `b11ce2f` (the ignore-rules row, "OWNER by hand"; `:180` after the edit,
because the hunk lands 2 lines lower); s640a's record above; row B205 (`:472`), which says "DONE this commit" for the landing that is `b11ce2f`.

**Labels:** the `.gitignore` block: ALREADY RECORDED (row `:178`, s640a READY). Putting `b11ce2f` into row B205: ALREADY RECORDED (row B205 itself; the
landing check's rule C2 asks for it). Nothing here CHANGES A RULING.

**Not searched:** the host, ser8 archives, the private repository, project files that are not in the repository, anything under `logs/`.

## 1. Does the package apply on b11ce2f?

Yes. `git apply --check --include=.gitignore package_item10.diff`: clean. `git apply --check --include=docs/TODO_CONSOLIDATED.md`: clean, "Hunk #1 succeeded
at 177 (offset 2 lines)". The two lines come from rows B205, B206, B207, B209 added above the row by `b11ce2f`. The `.gitignore` part of
`package_item10_land.diff` is byte-identical to the `.gitignore` part of s640a's `package_item10.diff` applied on `b11ce2f` (`cmp`).

## 2. The to-do edit (`todo_edit.diff`, also inside `package_item10_land.diff`)

Two rows change, nothing else:

- **The item's row, `:180`.** Its four cells are exactly the AFTER line of `todo_row.txt` (`cmp`: identical). "DONE this commit" is only in this row, as the
  landing check expects for the landing's own row.
- **Row B205, `:472`, one cell.** "DONE this commit (2026-12-23)" becomes "DONE `b11ce2f` (2026-12-23)". `b11ce2f` is the landing of the owner-notice writer.
  The form copies row B166, which `b11ce2f` already changed to "DONE `aafa0c0`". Without this, the landing check fails (section 4).

Left as is: the row's record pointer still names s640a's `docs/drafts/item10_ignore_rules_20261223/READY_item10.md`, as `todo_row.txt` has it. That folder lands
too. The lines that say "this commit" but are not table rows (`:5`, `:133`, `:1091`) are untouched. The landing check does not flag them.

## 3. Ignore checks on b11ce2f (`CHECK_IGNORE_item10_land.txt`)

Trees: `git archive b11ce2f | tar -x`, `git init -q`, the index filled with b11ce2f's own tracked list (4451 entries, `git add -f`), one local commit.
`base2` = b11ce2f. `pkg2` = the same plus the package, uncommitted.

- `git check-ignore --no-index -v -n` for the 25 sample paths of s640a's `CHECK_IGNORE_item10.txt`. BASE and NEW output are each byte-identical to s640a's
  BASE and NEW blocks on aafa0c0. The 19 draw, staging and seal samples are ignored by the new lines. `configs/scraper_6p2.json` is not ignored. The controls and
  the known gap (`.loop_snapshot_*`) are unchanged.
- The four files the notice writer landed (`utils/owner_notice.py`, `tests/test_owner_notice.py`, `tests/test_owner_notice_attack_s572a.py`,
  `tests/test_owner_notice_attack_s581a.py`) are **not ignored**, in BASE or NEW.
- `git ls-files -i -c --exclude-standard`: 117 files in BASE and 117 in NEW, byte-identical lists. The package hides no tracked file.

## 4. Proof on the new base

Run in this agent's worktree (real history, HEAD `b11ce2f`, the package applied uncommitted), one file at a time, `~/venvs/torch`, `CUDA_VISIBLE_DEVICES=''`,
`PYTHONDONTWRITEBYTECODE=1`, output to logs. Free memory before the run: 18 GB available of 21 GB. Every row is in `RESULTS_item10_land.tsv`.

**`scripts/todo_landing_check.py --base HEAD --include-untracked`: passes now.** Output with the package and this folder in place:

```
NOTE C2 line 180: row says 'this commit': hash to fill in after landing
todo landing check: pass against base HEAD
```

On `b11ce2f` without the package it exits 1: `FAIL C2 line 472: row says 'this commit' but was not changed by this landing; put the real landing hash in`
(row B205). The base red that s640a saw (row B166) is gone, because `b11ce2f` filled in `aafa0c0`. Run in a scratch tree with no history, the check
fails on every landing hash (C3, about 100 findings, in BASE and NEW alike), so it has to run in a tree with real history.

**Which files were rerun.** The only changes between the bases (`git diff --name-only aafa0c0 b11ce2f`) are 15 files under `docs/` and four new code files:
`utils/owner_notice.py` and its three tests. On the list, only the writer's own three tests import `utils.owner_notice`. So no code that a list file
imports has changed. What a new base can still change is what a file reads from `docs/` or from git (history, the index, ignore results). 34 of the 41
files read one or the other (`docs/` paths, or `git show/log/status/diff/rev-parse/ls-files/check-ignore/cat-file/merge-base`, found with `/bin/grep`), so all
34 were rerun. That covers every file that reads `docs/` or git history and all three that were not zero. **Seven results stand** from s640a on aafa0c0:
`test_observation_console_o1.py`, `test_s172_d6_1_flush_durability.py`, `test_b106_finalizer_alias_guard.py`, `test_b107_trial_end_flush.py`,
`test_watcher_dispatch_nollm_notify.py`, `test_watcher_retries_zero_r18.py` and `test_walk_forward_gate_core.py`. Each has no `docs/` path, no git call, no
`TODO_CONSOLIDATED` and no `owner_notice`, and no code it imports changed between the bases. Two of them name `.gitignore` (o1, d6_1), and the `.gitignore` is
the same in both packages.

**The notice writer's three test files are not added.** None of them names `.gitignore` or `TODO_CONSOLIDATED`, and none reads ignore rules
(`/bin/grep -E 'gitignore|TODO_CONSOLIDATED|check-ignore|ls-files'`: no match). So the project rule does not put them on the list.

**Results of the 34.** 31 exited 0 on the first pass. Three did not:

| File | NEW | BASE (`b11ce2f`, package reversed in the same worktree) | Same? |
|---|---|---|---|
| `tests/test_s172_window_anchor_brief_i_mutants.py` | first pass exit 1 in 2 s; **rerun alone on a clean tree: exit 0** (COMPLETION SENTINEL: PASS) | exit 0 | The first red was caused by my run order, not by the package. `test_ll6_inference_bundle.py` ran earlier and left 91 untracked `.py` files under its `--out` folder in `data/`. The mutant harness refuses to run while untracked `.py` files exist (its B43 check). s640a ran ll6 and ll8 last, so it did not hit this. |
| `tests/test_gate12_cleantree_admission.py` | exit 1, 30/31: only **W-NO-WEAKENING** | exit 0, 31/31 | **No. Caused by the package, and expected while it is uncommitted.** This is the "one more" of the three, and the brief calls all three "the same on the base", which is not right for this file. It was not the same in s640a's run either (s640a BASE 0, NEW 1). The gate requires `.gitignore` byte-identical to `HEAD:.gitignore`. **New here:** in scratch trees where the content is committed (`base2` = b11ce2f, `pkg3` = b11ce2f plus the package), W-NO-WEAKENING is **green in both**. Both trees show the same six other reds (R1-ANCHOR-INTEGRITY, C1-RED-OLD-ADMITS, C1-RED-NO-TREE-GUARD, C5A-RED-OLD-DIRTIES, M5-ANCHOR-MISSING-KILLED, M6-ANCHOR-DRIFT-KILLED, 25/31), because those gates need the real history. The two gate lists are identical (`diff`). |
| `tests/test_registry_ll_register.py` | exit 1: 1 failed, 8 passed, `test_ll_argv_behaviour` [A-LL-ARGV] | exit 1, the same test | **Yes, the same.** The `E` lines are identical (`diff` empty). It predates the package and does not involve `.gitignore` |

`scripts/todo_landing_check.py` (no arguments) exited 0 in the first pass, against exit 1 in s640a's run on aafa0c0. That is the row B205 fix above.

**Files left by the runs:** the walk-forward self-test (`data/e2e_wf_selftest_…`), ll6 and ll8 (`data/s658a_NEW_…`, `data/e2e_grader_selftest/`), s81b, step3 and step6
(`logs/…` of the worktree; not read), and `__pycache__/`. None existed before the run. `data/` and `logs/` are not tracked in `b11ce2f`. After an in-use check,
each was removed by its exact path. `git status --porcelain --ignored` then showed only the two package files. All reruns and base runs were made after that.

## 5. Landing

`landing_paths.txt`, 17 paths: `.gitignore`, `docs/TODO_CONSOLIDATED.md`, s640a's eight record files in `docs/drafts/item10_ignore_rules_20261223/` (byte copies
of the inputs; its `SHA256SUMS` still checks), and the seven files of this folder. By reading, `scripts/owner_land.py` takes `.gitignore`. It is not a
governed or hand-landed file (s640a READY section 5; unchanged in `b11ce2f`, which did not touch `scripts/owner_land.py`). None of the 17 paths is ignored
with the package in place.

The lead fills `~/tfm_worktrees/item10-land-20261223/` with the 17 files (b11ce2f + `package_item10_land.diff` + the two folders), then the owner runs:

```
cd /home/michael/distributed_prng_analysis && python3 /home/michael/distributed_prng_analysis/scripts/owner_land.py --worktree item10-land-20261223 .gitignore docs/TODO_CONSOLIDATED.md docs/drafts/item10_ignore_rules_20261223/package_item10.diff docs/drafts/item10_ignore_rules_20261223/READY_item10.md docs/drafts/item10_ignore_rules_20261223/PROOF_LIST_item10.md docs/drafts/item10_ignore_rules_20261223/RESULTS_item10.tsv docs/drafts/item10_ignore_rules_20261223/CHECK_IGNORE_item10.txt docs/drafts/item10_ignore_rules_20261223/landing_paths.txt docs/drafts/item10_ignore_rules_20261223/todo_row.txt docs/drafts/item10_ignore_rules_20261223/SHA256SUMS docs/drafts/item10_landing_set_20261223/package_item10_land.diff docs/drafts/item10_landing_set_20261223/todo_edit.diff docs/drafts/item10_landing_set_20261223/READY_item10_land.md docs/drafts/item10_landing_set_20261223/RESULTS_item10_land.tsv docs/drafts/item10_landing_set_20261223/CHECK_IGNORE_item10_land.txt docs/drafts/item10_landing_set_20261223/landing_paths.txt docs/drafts/item10_landing_set_20261223/SHA256SUMS -m "M1 item 10: ignore rules so new draw, staging and seal files never enter Git (.gitignore block); to-do row DONE, row B205 gets its landing hash b11ce2f"
```

Then dual-push as usual (`git push origin main && git push public main`).

**Proof summary (41 files on the list; each counted once, by its final run in NEW; rows in `RESULTS_item10_land.tsv`):**

1. **Exit 0: 39.** 32 rerun on `b11ce2f` (including `scripts/todo_landing_check.py`, and brief-I mutants on its clean rerun), plus 7 that stand from s640a.
2. **Not zero and equal to base: 1.** `tests/test_registry_ll_register.py` (`test_ll_argv_behaviour`, the same `E` lines on `b11ce2f` without the package).
3. **Not zero and not equal to base: 1.** `tests/test_gate12_cleantree_admission.py`, W-NO-WEAKENING only, because `.gitignore` is uncommitted. Green once committed (section 4).

**Removal at landing.** In-use check first, alone, then paste the deletes only if it prints nothing:

```
pgrep -af 's658a' | grep -v pgrep
```

```
chmod -R u+w /home/michael/s658a_scratch && rm -rf /home/michael/s658a_scratch
```

The api-agent worktree `/home/michael/.local/state/api-agents/worktrees/20261223-125357-s658a` is removed by the api-agent cleanup. `~/s658a_inputs/` is the lead's.

## Stopped on

1. **Two proof files are still not run** (as in s640a, Stopped on 1): `tests/test_beta_relay.py` and `tests/test_gemini_relay.py`. Auto mode refuses any command
   that contains their names. By reading, both write their own fixture `.gitignore` and never read the repository's. The lead or owner runs them before
   landing (commands in `PROOF_LIST_item10.md`).
2. After landing, row `:180` says "DONE this commit". The next landing puts the hash in, the same way this set does for B205.

## Limits

- **L1.** gate12's after-commit state was run in scratch trees without history, not in a real commit of the repository. Auto mode blocks repository commits.
  W-NO-WEAKENING is green there. The six history-bound gates cannot be judged there, and they are red the same way in both trees.
- **L2.** The seven files that stand were not rerun. The reason is by reading: no `docs/` or git reads, and no imported code changed between the bases.
- **L3.** The GPU files and land_defaults are not run, as in s640a (`PROOF_LIST_item10.md`, "Found but not run").
- **L4.** s640a's limits L2 (the `.loop_snapshot_*.json.tmp.*` gap) and L3 (whether the backup copies `predictions/`) still hold. Nothing here changes them.
- **L5.** My first two scratch trees (`base`, `pkg`) were built with `git add -A`, which leaves out the 117 tracked files that an ignore rule matches. Their
  `ls-files -i` count of 0 was wrong and is not used. The apply-check results from them stand, because `git apply --check` reads the working files. All
  reported ignore results come from `base2` and `pkg2`. `todo_edit.diff` was remade from `pkg2` and is identical.

## Finisher's addendum (2026-12-23): refit and proof record

The `.gitignore` block is the one reviewed on `b11ce2f`, byte for byte (`package_item10_land.diff`, applied with `--include=.gitignore`). The to-do edit is remade on the head of the moment: this row, the landing hash of row B179, a new top line. Row B205's hash and the documents landings since are already on main. `stage_item10.sh` of s698a is not used: it pins a history without them.

**Proof, 42 files, NEW against BASE. One red comes from the package being uncommitted: the transitional gate named below. No other does.** The trees the tests ran on differ from the landing tree in documents only (the to-do file, READY files and sums, item 5's exchange files).

SER8 (launcher, 2026-12-23 9:52 to 10:09 PM; NEW tree `a8965a02d708dc023ad0adcc9d89882621a2a35b`, BASE tree `71dd095cdf9fa260a4bd985e5030806a2623f744`, which is main with B179), 35 files, NEW 31 green:
- `test_registry_ll_register`: `test_ll_argv_behaviour` fails in both trees; same as base.
- `test_s172_phase4_coordinator`: Gate 22 in both trees, naming B179's three then uncommitted files; same as base, transitional.
- `test_step23_runtree_endpoints_proof`: the same 12 names fail in both trees there, because it needs VM101's host name; run on VM101 instead, NEW: 19 passed.
- `test_benching_switch`: red in NEW on SER8 only because `test_practice_streams` wrote in the same tree at that moment. Alone on VM101: 30 passed in 15.25s.

VM101 (finisher, 10:08 to 10:18 PM; NEW tree `1e664b0680f9e0293e4244793264718a34ae1c5f` on `a682fa7`): `todo_landing_check.py` pass; `test_step23_auto_proof` 21 passed; `test_switch_check` 15 passed; `test_registry_repair` 5 passed; `test_ll6_inference_bundle` 16 of 16 gates, 17 of 17 mutants; `test_ll8_attribution_cycle` 32 of 32 gates, 27 of 27 mutants.
- `test_gate12_cleantree_admission`: one failure, W-NO-WEAKENING, which reds while `.gitignore` differs from the last commit. Expected and transitional; it is rerun on a clean clone of the landed commit.

**Not run:** `scripts/diagnostics/e2e_walk_forward_selftest.py`. Its section W11 opens a copy of real draws by fixed path. Its last result is exit 0 (s658a, base `b11ce2f`). `tests/test_beta_relay.py` and `tests/test_gemini_relay.py` were not run either.

**B179's record, one sentence corrected (advisor, 2026-12-23 9:49 PM):** the three files that are red in B179's proof failed with the same test names in B161's own runs, and that code is main's code today. B179's READY says of those runs "not repeated"; this is the better statement of the same fact.
