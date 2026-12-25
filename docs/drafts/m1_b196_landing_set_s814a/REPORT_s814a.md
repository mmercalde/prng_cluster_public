## Prior record

**Searches run** (2026-12-24, worktree HEAD `a2341e6`; record set = `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/`, this folder left out):

- `/bin/grep -rlE 'B196' <record set>`: 11 files (listed in `READY_b196_land.md`, S1). None decides the row beyond row B196 itself.
- `/bin/grep -rlE 'X-B196-HOLDOUT|ld196|l106a|lc196|l075a|s814a' <record set>`: nothing on main.
- `/bin/grep -rlE 'one validation row|empty final training|apply_compare_k_folds' <record set>`: the to-do and four landing folders (B119, B137, B209, round A), the switch as landed off.
- `/bin/grep -rlE 'B196|test-holdout|test_holdout' docs/TB_RULING_* docs/PROPOSAL_* docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md docs/*_AUDIT.md`: only `docs/CHAPTER_6_AUDIT.md` (B1, B2, D17; opened at `:164-189`, `:318`).
- The documents of Gemini R1 and R2 finding 1, each opened at its line (`READY_b196_land.md`, second table).
- The test-file search of `PROOF_LIST_b196.md` over the whole tree with the package (123 files).
- `/bin/grep -n 'this commit' docs/TODO_CONSOLIDATED.md`: lines 5 and 448 hold round A's open hash; 150, 180, 1165 use the words otherwise.

| Item | Label |
|---|---|
| Row B196: compare mode passes and records the requested share | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:516`) |
| Switch `apply_compare_k_folds` on, `k_folds` 20 | CHANGES A RULING (row B119 `:438`, "off by default"); the owner's yes of 2026-12-24 9:48 AM is quoted in both Gemini requests, (d), and in this job's brief |
| The upper-end refusal and the warning | ALREADY RECORDED (Gemini R1 Q3, Q4; READY_ld196); NEW to the master list |
| Every limit in `READY_b196_land.md` | ALREADY RECORDED in its source (l066a via READY_lc196, l075a, l106a, Gemini R1, R2), except limit 19 (`docs/CHAPTER_6_AUDIT.md:179`), NEW |
| The texts that become untrue | ALREADY RECORDED (l075a M6, l106a M6); edited here |
| The S124 deeper clamp row (`:864`) | ALREADY RECORDED; not closed by this |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's words are taken from the requests and the brief), project files outside the repository, the builders' and attackers' `/tmp` folders, and the records not given (`ATTACK_l066a.md`, `READY_lb196.md`, `package_lc196.diff`, `delta_since_r1.diff`). Two steps were refused (below) and not retried.

## Inputs and rules

- First command `git rev-parse --short=7 HEAD`: `a2341e6`. Worktree clean.
- `~/s814a_inputs`: `sha256sum -c --quiet SHA256SUMS_lead` exit 0, 18 files.
- Run: no test, no repository program, no pipeline step, no GPU job, no network, no ssh. Only `git apply`, `git archive`, `git diff --no-index`, `/bin/grep`, `sha256sum`, `bash -n` on this folder's copy script, and two small text scripts of my own in `/tmp/s814a_scripts/` (outside every repository; removed at the end). No memory kill.
- Trees: one `git archive a2341e6` tree in `/tmp/s814a_tree.*` (with `git init`) and a scratch `/tmp/s814a_scr`; both removed at the end.

## Refused

1. A `/bin/grep` over the model's `PROOF_LIST_i25b.md` for the four not-run file names was refused by the permission check (the command named the Gemini relay's file). Stopped; not retried. I used B119's proof list on main (`docs/drafts/b119_landing_set_20261223/PROOF_LIST_B119.md`) for form, machine and times instead, and did not re-open the model's proof list.
2. A `/bin/grep` over three earlier landing folders on main for the same four names was refused by the auto-mode check ("Undermining Oversight"). Stopped; not retried. The reasons in `PROOF_LIST_b196.md` "Not run" come from the files' own docstrings, B119's proof record (read before the refusal) and one prior session record (the hip cache), named as such.
3. A `sed -i` on my own scratch table to replace one `?` cell was refused (it named the relay's test file). Not retried: the cell stays `?`, and the list's legend says what it means.

## 1. The package on HEAD

`git apply --check -v ~/s814a_inputs/b196/pkg/package_ld196.diff` in the worktree, then `git apply -v` in a `git archive a2341e6` tree after `git init`: all six paths "Applied patch … cleanly", **no offset, no fuzz**, no hunk failed. The six files after it:

| File | sha256 | = READY_ld196 |
|---|---|---|
| `agent_manifests/reinforcement.json` | `10f5159baadc2f0b7b910be80014d44cd78c8ab64a31ea5bf8942894b811316e` | yes |
| `meta_prediction_optimizer_anti_overfit.py` | `be2d2490cf4e1b05ba2621ee038aa1f5daea1fd86b9549a107d5bcb7f444234a` | yes |
| `tests/test_b136_step5_all_families_failed.py` | `d9c702a701ab0b86d0ce3239fa6207e7f6597a102c8fdd697f4a537ba04f7fdb` | yes |
| `tests/test_b35_step2_pin_default.py` | `58150a980b93e4a5e4c28e4dbc5f274faa6e302b325302488979e2b5d97d270c` | yes |
| `tests/test_step5_old_vmap_guard.py` | `a3f3e5ec27d497d6cfd34f94cf75b7a07a9e7963a7d76c3cbd7ddbfa8466fca3` | yes |
| `tests/test_b196_compare_test_holdout.py` | `d33065dc6a091a62b495da7c0da102c6d268e12f890c2c69981103d35451c7f9` | yes |

None of the six changed between the build base `ebb6f68` and `a2341e6` (9 commits). The "before" hashes on `a2341e6` equal the R2 request's.

## 2. READY

`READY_b196_land.md`: prior record with Gemini R2 finding 1's documents opened at their lines; builders, attacks, read and both reviews; five sentences; **ON**, word for word: "The owner said yes on 2026-12-24 9:48 AM to `apply_compare_k_folds` on, `k_folds` 20 for all four families, with this landing.", the manifest lines that carry it (`agent_manifests/reinforcement.json:116-122`, `:123-127`, `:190`, `:191`, `:197`, `:198`) and what a WATCHER run does differently from main, by file and line.

## 3. Limits

Twenty, one sentence each, in `READY_b196_land.md`, "Limits", each code place opened on the tree with the package. All read so, with two notes: Gemini R2 finding 3's `KFold` failure is main's (only the warning line before it is new), and finding 4 covers both allowed edge shares of the test, not only the largest. Fifteen (l075a M1, M3, M4) is the only one I could not open: those faults exist only in the attackers' harnesses.

## 4. Exchange

`exchange/to_gemini/` (both requests), `exchange/from_gemini/` (both reviews), byte for byte the inputs (sha256 equal to the ledger rows' request and reply hashes). `exchange/gemini_ledger_b196.diff` on `a2341e6`: the two X-B196-HOLDOUT lines, R1 then R2, after the X-M1-ITEM41 line (the last line on main), each byte for byte the `+` line of the relay's own diff (`exchange/as_given/`). On `a2341e6` R1's as-given diff does not apply (`git apply --check`: "patch failed: docs/exchange/GEMINI_LEDGER.md:8"; it was made when X-M1-ITEM19 was the last line). R2's as-given diff applies by itself, but it would put the R2 line with no R1 line before it; use `gemini_ledger_b196.diff`, which carries both. Applies with `git apply --check -v`; the ledger then has 15 lines. The table of findings: `exchange/FINDINGS_TABLE.md` (and the shorter one in the READY).

## 5. The to-do and Chapter 6

`todo_edit.diff` on `a2341e6` (applies, no offset): a new top line for B196 with "at this commit" left open; round A's top line and row B129's "landed this commit" get `cbe9799`; rows B119 and B196 as below. `chapter6_edit.diff` (applies): three places. The row on the fold clamp (S124, `docs/TODO_CONSOLIDATED.md:864`) is not touched.

| Where | Before | After | Code line that makes it so |
|---|---|---|---|
| to-do `:438` row B119 | "**The switch is off by default** (`agent_manifests/reinforcement.json`), so a stock run still trains its compare children at 5 folds." | "The switch was off by default at `6f70b93`. **Since this commit it is on in `agent_manifests/reinforcement.json`** (row B196; owner 2026-12-24 9:48 AM), so a WATCHER Step 5 run passes its `k_folds` of 20 to every compare child; a direct command line keeps it off (…`:4831`, …`parameter_registry.py:386`)." | `agent_manifests/reinforcement.json:198` (`true`), `:197` (`20`); `meta_prediction_optimizer_anti_overfit.py:897-902`, `:949-950`; `agents/watcher_agent.py:3245-3248` |
| to-do `:438` row B119 | "`--test-holdout` is still not passed: row B196." | "Since this commit a `--test-holdout` other than the default 0.2 is passed to every child: row B196." | `meta_prediction_optimizer_anti_overfit.py:4984`, `:959-960` |
| to-do `:516` row B196, status | "OPEN, not built; built after B119 lands" | "DONE this commit (2026-12-24). Compare mode passes a `--test-holdout` other than the default 0.2 … Record `docs/drafts/m1_b196_landing_set_s814a/READY_b196_land.md`" (the full cell is in the diff) | `:4984`, `:959-960`, `:921-922`, `:5189-5190`, `:600-611`, `:2891-2898`; manifest `:125`, `:198` |
| Chapter 6 `:729-736` (B2, Gemini R2's `:726`) | ends "`--output-dir`, `--enable-vmap` and `--persistent-workers` are dropped the same way." | adds: "*Changed 2026-12-24 (rows B119, B196):* the switch `apply_compare_k_folds` is on in WATCHER's manifest (`agent_manifests/reinforcement.json:198`), so the parent's `--k-folds` now reaches every child (`mpo:949-950`); the other three flags still do not (`mpo:942-1047`)." | manifest `:198`; `mpo:949-950`; `mpo:942-1047` (no `--output-dir`, `--enable-vmap` or `--persistent-workers` added to the child command) |
| Chapter 6 `:985-986` | "*BROKEN, B2:* in compare mode the parent's `--k-folds`, `--output-dir`, `--enable-vmap` and `--persistent-workers` are not forwarded to the per-family children (`:230-259`); see §7.2 note." | "*BROKEN, B2:* in compare mode the parent's `--output-dir`, `--enable-vmap` and `--persistent-workers` are not forwarded to the per-family children (`:230-259` at `a15b524`; `mpo:942-1047` on 2026-12-24); see §7.2 note. `--k-folds` was on this list until 2026-12-24: a WATCHER run now passes it to every child (rows B119, B196; `agent_manifests/reinforcement.json:198`, `mpo:949-950`)." | same |
| Chapter 6 `:1257` (table 14.1, B2) | "Compare-mode child command omits it (`mpo:230-259`); host logs 15/15 children at 5 folds" | "Compare-mode child command omitted it (`mpo:230-259` at `a15b524`); host logs 15/15 children at 5 folds. *2026-12-24 (rows B119, B196):* a WATCHER run now passes it to every child (switch `apply_compare_k_folds` on, `agent_manifests/reinforcement.json:198`; `mpo:949-950`), and a `--test-holdout` other than 0.2 as well (`mpo:959-960`); `--output-dir`, `--enable-vmap` and `--persistent-workers` still are not (`mpo:942-1047`)" | same, and `mpo:959-960` |

The "0.2" in row B196's own text ("each child uses the default 0.2") describes the fault as found and is kept. `docs/CHAPTER_6_AUDIT.md:179` (B2 heading) also stops holding for WATCHER runs; it is a dated audit, not edited (READY limit 19).

## 6. Proof list

`PROOF_LIST_b196.md`: 80 files (78 to run, 79 jobs; 2 not run), plus 2 GPU files for the lead. `land_defaults`: `CLAUDE.md:428` quoted; nobody has run it on this package; both parts are owed, alone on the Kamrui. Not run, with reasons: `tests/test_ll_feature_settings.py`, `tests/test_gemini_relay.py`, `tests/test_dataset_release.py`, `tests/test_preflight_cleanup_r1_fixes.py` (the last two name no changed path).

## 7. Landing paths

`landing_paths.txt`: 29 paths, one commit with the exchange inside it. `scripts/owner_land.py` refuses one, `agent_manifests/reinforcement.json` (`:87`, `:547-550`), so the whole set goes in one commit by the owner's hand: `HAND_LANDING_b196.md`, in the form of round A's record on main (`docs/drafts/b129_round_a_land_20261224/HAND_LANDING.md`), with `land_copy_b196.sh` (round A's copy script, paths changed) and `landing_sha256.txt` (17 lines; this folder's own files by `SHA256SUMS`).

## 8. How to see whether an earlier landing moves a line

Items 9, 50, 25 part b, 24, 54, 27 and 6 are named to land before this one. On the main of that moment, `M`, in the main checkout:

1. **The package.** `git diff --stat a2341e6 M -- agent_manifests/reinforcement.json meta_prediction_optimizer_anti_overfit.py tests/test_b136_step5_all_families_failed.py tests/test_b35_step2_pin_default.py tests/test_step5_old_vmap_guard.py tests/test_b196_compare_test_holdout.py` empty: no line of the package moved, and its six hashes hold. Not empty: in a `git archive M` tree outside every repository, `git init`, then `git apply --check -v package_b196_land.diff` (without `git init` it skips every file and exits 0). An offset is a line move; name it and recompute the hashes. A failed hunk is a refit for the package's builder, not a document change. A changed manifest on main is the owner's (hand-landed). If `tests/test_b196_compare_test_holdout.py` exists on `M`, stop and ask the lead.
2. **The lines the READY cites in other files.** `git diff --stat a2341e6 M -- agents/watcher_agent.py agents/watcher_dispatch.py agents/registry/parameter_registry.py train_single_trial.py scripts/owner_land.py scripts/gate12_parity_gate.py scripts/proof_main_reds.json docs/PROOF_CORE_LIST.md CLAUDE.md`. For each file listed, find the line again: `/bin/grep -n 'step_timeout_overrides={0: 1, 1: 0, 5: 360}' agents/watcher_agent.py`; `/bin/grep -n 'WatcherConfig(use_llm=False)' agents/watcher_dispatch.py`; `/bin/grep -n 'if isinstance(value, bool):' agents/watcher_agent.py`; `/bin/grep -n '"survivors_with_scores\*.json": 50' agents/watcher_agent.py`; `/bin/grep -n 'name="apply_compare_k_folds"' -A5 agents/registry/parameter_registry.py`; `/bin/grep -n 'HAND_LANDED_DIRS' scripts/owner_land.py`. Item 25 part b changes `agents/watcher_dispatch.py` (its READY), so `:971` will move.
3. **The to-do.** `git apply --check todo_edit.diff` fails once any landing rewrites the top line (each does). Redo by hand: the earlier landing's "at this commit" becomes "at `<its sha>`" and its rows' "this commit" the same sha; this set's top line goes on top. If row B129's "landed this commit" already reads `cbe9799`, and round A's top line already reads "at `cbe9799`", drop those parts. `git diff a2341e6 M -- docs/TODO_CONSOLIDATED.md | /bin/grep -E '^[-+]\| (B119|B196) '` empty means rows B119 and B196 are untouched and their hunks hold. The file's sha256 then differs from `landing_sha256.txt` and is renewed there.
4. **Chapter 6.** `git diff --stat a2341e6 M -- docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md` empty: `chapter6_edit.diff` applies as made.
5. **The Gemini ledger.** `exchange/gemini_ledger_b196.diff` applies while the X-M1-ITEM41 line is the last (`tail -1 docs/exchange/GEMINI_LEDGER.md`). Item 25 part b adds two X-M1-ITEM25B lines; any other Gemini round adds its own. Then add the two X-B196-HOLDOUT lines, byte for byte the `+` lines of `exchange/gemini_ledger_b196.diff`, R1 then R2, as the new last lines; renew the hash.
6. **Paths taken.** `git ls-tree -r --name-only M -- docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts/b196_gemini_r1_20261224 docs/drafts/b196_gemini_r2_20261224 docs/drafts/m1_b196_landing_set_s814a tests/test_b196_compare_test_holdout.py | /bin/grep -i b196` must print nothing.
7. **The proof list.** Run the search of `PROOF_LIST_b196.md` again on `M` with the package: a new test file that names a changed path (item 41's came this way) is one more line of the list.

Nothing here measures hit rate, and nothing here judges by whether a seed is found.
