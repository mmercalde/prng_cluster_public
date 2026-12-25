## Prior record

**Searches run** (s809a, 2026-12-24, worktree HEAD `c72540e`; the commands and scopes in full are in `READY_i50_land.md`, "Prior record", S1 to S7):

- S1 `/bin/grep -rlE 'ITEM50|item 50[^0-9]|strict-inputs|lm50|l108a|l081a'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/`: nothing on main.
- S2 `/bin/grep -nE 'Step 6 re-reads|bytes actually' docs/TODO_CONSOLIDATED.md`: row `:221`, the one that holds item 50.
- S3 `/bin/grep -rlE 'actual.byte|bytes actually (loaded|consumed|used)'` over the record set: the to-do and seven Beta reviews (names only).
- S4 `/bin/grep -nE '^\| B23[3-9] '` over the to-do: none.
- S5 `git diff --name-only 8b4c015 HEAD`; S6 `scripts/owner_land.py` and `scripts/gate12_parity_gate.py` at the cited lines; S7 the inputs and item 41's set on main.

| Item | Label |
|---|---|
| Step 6's records name the bytes it used (item 50) | ALREADY RECORDED: to-do `:221`, handoff `:93` |
| The package, its review, attack and read | NEW to main |
| Its limits | ALREADY RECORDED in the three records this set lands; NEW to the to-do |
| The brief's `TODO_CONSOLIDATED.md:215` is now another row | NEW, records only |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree and its scratch, the Kamrui, SER8, the rigs, the private repository, `logs/`, project files outside the repository, the builder's and l108a's scratch and probes, `package_lh50.diff` (not given), the seven Beta reviews of S3 beyond their names.

## What was done

- First command `git rev-parse --short=7 HEAD`: `c72540e`. In `~/s809a_inputs`, `sha256sum -c --quiet SHA256SUMS_lead`: exit 0, no output (all 26 match).
- No test, no Python file of the repository and no program of the repository was run. Run: `git apply --check`/`git apply` on `git archive` trees under `/var/tmp/s809a_t` (outside every repository, each after `git init`), `git diff --no-index` to build two diffs, `sha256sum`, `grep`, `sed`, and two scratch scripts of my own (`scan.sh`, `mk_todo.py`, outside the repository). No commit, push, branch or stash; no network, no ssh; no dataset, pointer, draw, ledger or key file read; no process killed for memory.
- **One step not done, by the rules:** I did not open the relay's own test file (its name is a denied word in this session's command rules; item 41's set hit the same refusal). It is named by path only in `PROOF_LIST_i50.md`.

## Point by point

1. **The package applies on `c72540e`: yes.** All seven files "Applied patch … cleanly", `--whitespace=error-all`, no offset. The seven sha256 equal READY_lm50's list; `git diff --stat 8b4c015 c72540e -- <seven paths>` is empty, so there is no difference to explain. `package_i50_land.diff` = `package_lm50.diff` (`c9f27bae…`).
2. **`READY_i50_land.md`:** opens with `## Prior record`; who built (Codex, last round cx-lm50), attacked (l081a), reviewed (Gemini R1) and read (l108a); five sentences; 15 limits, one sentence each, with GAP 1, GAP 2, NIT 1, NIT 2 of l108a and l081a's GAP 3 whole, the six uncaught faults, Gemini Q1.2 and Q4.2; each code place opened on a tree with the package: all read as the records say (one cite one line off: l108a's `training_diagnostics.py:218` is `:219`).
3. **`exchange/`:** request (`7c0dc940…`) and review (`178b9fef…`), equal to the hashes in the ledger line. **The given ledger diff fails on `c72540e`** (it expects X-M1-ITEM19 last; X-M1-ITEM7, X-M1-ITEM45 and X-M1-ITEM41 now follow it). Built again on `c72540e` as `exchange/gemini_ledger_i50.diff`, after the X-M1-ITEM41 line; its `+` line is byte for byte the given one (`diff` of the two `+` lines: equal); it applies. What became of Gemini's R1, point by point: `READY_i50_land.md`, "Gemini R1, point by point" (3 fixed in cx-lm50, 6 limits, 4 outside).
4. **`todo_edit.diff`:** the row that holds item 50 was found by search (`:221`), so **no row B233**. The row gets a bracket "M1 item 50 LANDED this commit", with the option, off as shipped, and what must be true before it goes on; the row stays OPEN. The top lines: this set's line "at this commit", item 41's line now "at `c72540e`", and `c72540e` filled into row B203. Applies on `c72540e`.
5. **`PROOF_LIST_i50.md`:** 59 lines (4 package, 27 naming `prediction_generator` or `model_factory`, 12 more of the core list, 11 more for `.gitignore`, 5 more for the to-do), plus the files not run and why. 20 lines are marked OWED by the read. Known reds `ENC` (with its text, which changes by design) and `G61` (its text is not in the given records), `test_ll_argv_behaviour`, `E09`, `E28`.
6. **`landing_paths.txt`:** 21 paths in one commit, the exchange inside it. `scripts/owner_land.py` refuses none (no path in `GOVERNED_FILES`, `HAND_LANDED_FILES` or under `HAND_LANDED_DIRS`), so there is no `HAND_LANDING_i50.md`. (No item 9 record is on main to compare with.)
7. **Earlier landings:** `READY_i50_land.md`, "Landing order", steps 1 to 4: a `git diff --stat c72540e M` over the package's files and the cited files, then `git apply --check` on a fresh tree. From `docs/` on main: round A touches `agents/watcher_agent.py` and its test, maybe `tests/test_why_report_flags.py` (a core file of this proof); B196 touches Step 5 (`meta_prediction_optimizer_anti_overfit.py`), which `ENC` counts; item 6's first package is already in the base; items 9, 24, 27, 54 have no record on main naming their files. **None of their packages was seen**; none is named on main as touching one of the seven files. Every one of them will break `todo_edit.diff` (top line), and any Gemini landing breaks the ledger diff (redo by hand, READY steps 3 and 4).

## The option

`prediction_generator.py --strict-inputs`, default `off` (`:1969`), scored mode only (`:2099`). **Off as shipped**: nothing in the repository passes it. What turning it on would change: `READY_i50_land.md`, "The option stays off as shipped".

## Files

Top level: `READY_i50_land.md`, `PROOF_LIST_i50.md`, `REPORT_s809a.md`, `landing_paths.txt`, `package_i50_land.diff`, `todo_edit.diff`, `SHA256SUMS`. Sources, not landed as such: `exchange/` (request, review, ledger diff) and `records/` (`item50_gemini_r1_20261224/ATTACK_l081a.md`, the folder the request cites; `m1_item50_fix3_20261224/READY_lm50.md` and `ATTACK_l108a.md`, the folder READY_lm50 names). `/var/tmp/s809a_t` removed at the end.

## Open for the lead

The Gemini request names `package_lh50.diff` and `READY_lh50.md` in `docs/drafts/item50_gemini_r1_20261224/`; only the attack lands there (`package_lh50.diff` was not given). Also: whether the `.gitignore` group and `tests/test_ll_feature_settings.py` run.

Nothing here measures hit rate.
