# s799a: each changed sentence, old and new
Made by a sentence-level `difflib` comparison of s777a's file (old) and this set's file (new); a sentence is split after `.`, `;` or `:` when the next one starts with a capital, a backtick, `*`, `(`, `"` or `|`. Table rows count as one sentence. "(none)" means the sentence is added or removed as a whole.

## READY_i45_land.md

### READY_i45_land.md change 1 (insert; old sentences 0, new 32)

Old:
> (none)

New:
> This READY is s777a's, brought up to date by s799a (2026-12-24) on `ebb6f68` with items 25 and 7 under it and the two tests of cx-lw45 added.
> Each changed sentence, old and new:
> `CHANGES_s799a.md`.
> **Searches run by s799a** (worktree HEAD `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`; first command `git rev-parse --short=7 HEAD` printed `ebb6f68`):
> - T1 `git grep -c -E '\bB97\b|item 45\b|ITEM45|TFM_WATCHER_HALT|WATCHER_HALT_RUNBOOK|durable halt|\(45\)|lw45|l093a|test_stage4_miner_launch|test_why_report_auto' HEAD -- CLAUDE.md AGENTS.md docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md 'docs/TEAM_BETA_*'`: the v1.4a strategy 2 (`:67`, `:96`, as in s777a);
> `docs/TODO_CONSOLIDATED.md` 4 (`:112`, `:394`, `:402` row B97, which s777a found at `:108`, `:390`, `:398`; and `:413` row B108).
> Row B108, read in full:
> `tests/test_why_report_auto.py` once sent real Telegram messages;
> DONE, landed `c265d3c` (gate `W2.no_real_sender`).
> - T2 `git grep -l -E 'ITEM45|item 45\b|TFM_WATCHER_HALT|item45|lw45|l093a' HEAD -- docs/exchange docs/drafts`: no hit.
> Neither X-M1-ITEM45, its records, s777a's set nor lw45 is on main.
> - T3 `git log --oneline d563a51..HEAD` (3 commits:
> `4128f4f` U4, `e221909` X-M1-ITEM17, `ebb6f68` item 49) and `git diff --stat d563a51 HEAD` on the 12 paths of item 45, lw45's three, `docs/exchange/` and the to-do: only the to-do and four X-M1-ITEM17 files in `docs/exchange/` (none of this set's).
> `docs/exchange/GEMINI_LEDGER.md`, `scripts/owner_land.py`, `scripts/gate12_parity_gate.py`: unchanged (`git diff --quiet`, exit 0).
> - T4 `git grep -n -iE 'round A\b' HEAD -- docs/TODO_CONSOLIDATED.md 'docs/TEAM_BETA_*'`: strategy `:43` ("Kamrui — round A attack (34)") and `:74` ("B109 critical path: round A/B, ..."); the to-do does not name it.
> - T5 the inputs (`~/s799a_inputs`, 18 files, `sha256sum -c --quiet SHA256SUMS_lead` exit 0): s777a's set (`set/`), item 25's and item 7's packages, `package_lw45.diff`, `READY_lw45.md` and their sums.
> | Item raised by s799a | Label |
> |---|---|
> | Item 45 lands behind items 25 and 7 (M1 item 45 requirement, one stop flag for all) | ALREADY RECORDED (the brief); measured here: it applies |
> | The two corrected tests and the recorded patch go in the same commit (advisor, 2026-12-24 1:38 PM) | ALREADY RECORDED (the brief;
> `READY_lw45.md`);
> NEW to the repository |
> | Two of item 45's sums change because items 25 and 7 stand under it | NEW (measured here) |
> | lw45 applies on that tree with no offset and gives READY_lw45's three sums | NEW on `ebb6f68` (READY_lw45 measured it on `4128f4f` with items 25 and 45, not item 7) |
> | lw45 is refused by `--whitespace=error-all` and applies with git's default | ALREADY RECORDED (`READY_lw45.md`, "Package") |
> | Items 25 and 7 add two test files that name item 45's changed paths | NEW (measured here) |
> | `tests/test_why_report_auto.py` sends no real message | ALREADY RECORDED (row B108, DONE `c265d3c`;
> READY_lw45 "the sender guard passed") |
> | Round A's change to `gate12_launch.sh` turns the Stage 4 test's pinned sum red | ALREADY RECORDED (`READY_lw45.md` point 6, "Next launcher landing"); restated |
> | Anything that changes a ruling | none |
> **Not searched by s799a:** the same as s777a below, and also: the builder's proof logs (`/tmp/lw45-proof`, not given), the READYs and records of items 25 and 7 (only their packages given), l093a's reading (not yet written), the packages of round A and item 24.
> ### Earlier searches (s777a, on `d563a51`), kept as written

### READY_i45_land.md change 2 (replace; old sentences 2, new 3)

Old:
> `d563a51064f0a79ba02ec68036d72ff247b42652`** (main, the X-M1-ITEM25 and X-M1-ITEM19 exchange commit).
> Proof and scratch folders: none left (`/tmp/s777a.304jgK` removed at the end of the job).

New:
> `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`** (main, the M1 item 49 landing), with item 25 (`package_i25_on_item20.diff`) and then item 7 (`package_i7_on_item25.diff`) landed before this set.
> The set's earlier base was `d563a51` (s777a).
> Proof and scratch folders: none left (s799a's `/tmp/s799a.*` trees removed at the end of the job).

### READY_i45_land.md change 3 (insert; old sentences 0, new 1)

Old:
> (none)

New:
> The same commit carries two tests that item 45's change made untrue, and one recorded patch, as corrected by Codex in cx-lw45 (`package_lw45.diff`, `READY_lw45.md`; advisor, 2026-12-24 1:38 PM): see "The two tests" below.

### READY_i45_land.md change 4 (replace; old sentences 2, new 3)

Old:
> On a `git archive d563a51` tree, `git apply --check -v --whitespace=error-all` passes: 40 hunks, no fuzz, no text refit. 13 hunks land at an offset:
> `agents/watcher_agent.py` hunks 6-16 by +30 lines (B119, `6f70b93`), `chapter_13_orchestrator.py` hunk 1 by +2 (item 20, `496fa25`), `tests/test_why_report_flags.py` hunk 1 by +32 (B119).

New:
> On a `git archive ebb6f68` tree with item 25's and then item 7's package applied, `git apply --check -v --whitespace=error-all` passes: 40 hunks, no fuzz, no text refit. 13 hunks land at an offset:
> `agents/watcher_agent.py` hunks 6-16 by +30 lines (B119, `6f70b93`), `chapter_13_orchestrator.py` hunk 1 by +8 (item 20, `496fa25`, +2; items 25 and 7 together +6), `tests/test_why_report_flags.py` hunk 1 by +32 (B119).
> On `d563a51` alone the Chapter 13 offset was +2.

### READY_i45_land.md change 5 (replace; old sentences 1, new 1)

Old:
> | Changed file | sha256 after the package (on `d563a51`) | Same as READY_lg45? |

New:
> | Changed file | sha256 after the package (on `ebb6f68` with items 25 and 7) | Same as READY_lg45? |

### READY_i45_land.md change 6 (replace; old sentences 1, new 2)

Old:
> | `agents/watcher_dispatch.py` | `3b07490f6bb8eb497e8380743c32404523d9c25506f425facd3463e6e1874dda` | yes |

New:
> | `agents/watcher_dispatch.py` | `5f3548c67ef02e471afe555486376abdf1e4753b038a623b347cb2d4388a5170` | no: item 25's lines (s777a on `d563a51`:
> `3b07490f6bb8eb497e8380743c32404523d9c25506f425facd3463e6e1874dda`, equal to READY_lg45) |

### READY_i45_land.md change 7 (replace; old sentences 1, new 2)

Old:
> | `chapter_13_orchestrator.py` | `7274dd5575e99f145ce0de62a6146ae72de9f3cff1e31f129b67ed447bada0b1` | no: item 20's lines |

New:
> | `chapter_13_orchestrator.py` | `f2dccc03deed308c87103e77ba12c33953ae0f4b553dc98ebd0ecf4277252319` | no: item 20's, item 25's and item 7's lines (s777a on `d563a51`:
> `7274dd5575e99f145ce0de62a6146ae72de9f3cff1e31f129b67ed447bada0b1`) |

### READY_i45_land.md change 8 (replace; old sentences 2, new 14)

Old:
> All 12 equal the hashes the Gemini request lists for `36c0a3b`.
> So the bytes Gemini read are the bytes that land; the three files that differ from READY_lg45 differ only by B119's and item 20's lines, as the request says.

New:
> Ten of the 12 equal the hashes the Gemini request lists for `36c0a3b`; on `d563a51` all 12 did (s777a).
> `agents/watcher_dispatch.py` and `chapter_13_orchestrator.py` now also hold item 25's and item 7's lines, and no hunk of item 45 overlaps them: item 45 alone on a `git archive ebb6f68` tree gives s777a's two hashes (`3b07490f…`, `7274dd55…`).
> So item 45's lines that Gemini read are the lines that land; the four files that differ from READY_lg45 differ only by B119's, item 20's, item 25's and item 7's lines.
> Then `package_lw45.diff` on the same tree:
> `git apply --check -v` passes with no offset and no fuzz.
> With `--whitespace=error-all` it is refused, for one added blank context line encoded as a space (line 21 of the diff;
> `READY_lw45.md`, "Package"), so it is applied with git's default, which warns and exits 0.
> `bash -n gate12_launch.sh` exits 0 on the result.
> After `git apply`:
> | Changed file (lw45) | sha256 after both packages (on `ebb6f68` with items 25 and 7) | Same as READY_lw45? |
> |---|---|---|
> | `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff` | `132e65b8abee9eb0e011814fd766884b2209e6966638cea71f21fb17054eb5d9` | yes |
> | `tests/test_stage4_miner_launch.py` | `8026a691405995f5c8b0036df9733feaa97617ae8bbda80a7a9289a1cf15c15c` | yes |
> | `tests/test_why_report_auto.py` | `bf5771e6482084e0fb943805609c4c0e9fa53ed774c22a69dd183f22de9d378e` | yes |

### READY_i45_land.md change 9 (insert; old sentences 0, new 5)

Old:
> (none)

New:
> The three commits after `d563a51` (`4128f4f` U4, `e221909` X-M1-ITEM17, `ebb6f68` item 49) change none of the 12 paths and none of lw45's three.
> Line numbers in the next sections and in the Gemini table are on the `d563a51` package tree, as s777a read them.
> With items 25 and 7 under it, `chapter_13_orchestrator.py` moves by +6 at the stop check (`:269` is `:275`), by +37 at `:704` (`:741`) and by +48 at `:1501-1502` (`:1549-1550`);
> `agents/watcher_dispatch.py` moves by +52 from `:521` on (`:564` is `:616`).
> The other files' lines are unchanged.

### READY_i45_land.md change 10 (replace; old sentences 1, new 32)

Old:
> - **Nobody has run a test on `36c0a3b` or `d563a51`.** The landing proof (`PROOF_LIST_i45.md`) is the first run on this base, and it is the answer to Gemini's Q6.

New:
> - **The two tests (lw45):** built by Codex, cx-lw45, on `4128f4f` with items 25 and 45 applied (not item 7).
> Read by a Claude agent that wrote neither test, l093a; its result goes in the one marked place under "READY" below.
> - **Nobody has run a test on `36c0a3b`, `d563a51` or `ebb6f68` with this package.** cx-lw45 ran only the two test files it changed, on `4128f4f` with items 25 and 45 (`READY_lw45.md`, "Whole-file runs").
> The landing proof (`PROOF_LIST_i45.md`) is the first run on this base, and it is the answer to Gemini's Q6.
> ## The two tests (cx-lw45)
> `package_lw45.diff` changes three paths and nothing else:
> `tests/test_stage4_miner_launch.py`, the recorded launcher diff it applies, `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff`, and `tests/test_why_report_auto.py`.
> No production line changes.
> From `READY_lw45.md` and the diff, read in the tree above.
> **`tests/test_stage4_miner_launch.py` and its recorded launcher diff.**
> - *Before:* the test built the Stage 4 launcher by applying the recorded diff to `gate12_launch.sh` as git HEAD held it, and checked the result.
> The recorded diff's step 4 took `--clear-halt` out of the WATCHER line (`-... --clear-halt --run-pipeline`, `+... --run-pipeline`) and added the Stage 4 settings block after `source ~/venvs/torch/bin/activate`.
> The halt flag was a stand-in, named in a stand-in `agents/safety/kill_switch.py` in the test's scratch tree;
> P10 asserted that a standing flag stops the launcher and is left in place.
> - *Why item 45 made that untrue:* item 45 changes `gate12_launch.sh` itself.
> It adds a shared stop check after `source ...activate` and before anything is prepared, and it takes `--clear-halt` out of the WATCHER line (`gate12_launch.sh:82-95`, `:480`).
> The recorded diff no longer fits the launcher it is applied to: with items 25 and 45 the original test gave 12 of 24 (`READY_lw45.md`, run table, `red-stage4.log`).
> - *Now:* the recorded diff is refitted to the launcher after item 45: its first hunk is split into the directory change and the settings block, which now comes after the shared stop check; the step 4 and last hunks move down 14 lines; the WATCHER line without `--clear-halt` is context, no longer a change.
> The test compares the whole launcher to the reviewed bytes after item 45 (`BASE_SHA256`, `tests/test_stage4_miner_launch.py:43`, checked at `:67`) instead of git HEAD, and asks for an exact patch with no fuzz.
> A new check P11 sets `TFM_WATCHER_HALT_PATH` to a lasting flag in its scratch folder, with only that flag standing, and asserts the launcher's own stop check refuses with exit 1 and the original reason before the settings block, and leaves the flag; with no flag it reaches the settings block.
> P10 stays.
> Each run gets a new scratch folder, and the live staging path is compared as text.
> Builder's runs: 25 of 25 with items 25 and 45; 12 of 25 with item 25 alone.
> **`tests/test_why_report_auto.py`.**
> - *Before:* its check `W2.installed_hook` started the installed WATCHER in a small driver, which took WATCHER's safety module from an archived scratch copy, with a stand-in for names the copy lacked.
> - *Why item 45 made that untrue:* item 45's WATCHER imports names that only item 45's `agents/safety/kill_switch.py` has (`agents/watcher_agent.py:247`:
> `configured_halt`, `default_halt_path`, `probe_halt`, `RESTART_HOLD`).
> With the archived copy, the installed check failed and its planted fault was not caught (19 of 24, 16 of 21 faults killed, `READY_lw45.md`, `red-why.log`).
> - *Now:* the driver loads the real `agents/safety/kill_switch.py` that sits beside the tested policies, under its own module name, and removes `TFM_WATCHER_HALT_PATH` and `TFM_WATCHER_HALT_LEGACY` from its environment, so the test's own fake stop stays local.
> The archived replay checks keep the scratch copy.
> The check's markers, policy, behaviour, control and planted-fault criteria are unchanged.
> Builder's runs: the installed check passed and its planted faults were caught on both trees (items 25 and 45; item 25 alone), 20 of 24, 17 of 21; the file as a whole stays red (limits below).

### READY_i45_land.md change 11 (insert; old sentences 0, new 21)

Old:
> (none)

New:
> ### The two tests' limits (from `READY_lw45.md`, as they stand)
> 1.
> The whole of `tests/test_why_report_auto.py` has not been seen green.
> Three synthetic model-runner checks and `W2.owner_patch` were red before and after cx-lw45, on both trees; their children stop on `ModuleNotFoundError:
> No module named 'optuna'`.
> Four runner planted faults could not be counted, since their clean checks were already red.
> 2.
> The builder ran on `4128f4f` with items 25 and 45 and without item 7, not on `ebb6f68`.
> Nobody has run either file with all of items 25, 7 and 45.
> 3.
> `package_lw45.diff` is refused by `git apply --whitespace=error-all` (one added blank context line encoded as a space); it applies with git's default, which warns.
> 4.
> The Stage 4 session runbook still holds the old derived-script hash literals (`docs/drafts/pwc_backup_stage4_v1/SESSION_RUNBOOK.md:326`, `:363`); the derived script after the refit has sha256 `3169d5531be4ae11eb6fe6eb8a72d66e72626c32677b10d9929e6475f0bbac5f` (`READY_lw45.md`, "Runbook").
> That file is not in this commit.
> 5.
> `tests/test_stage4_miner_launch.py` pins the whole of `gate12_launch.sh` after item 45 (`:43`).
> Any later change to the launcher turns its first check red until that sum and the recorded diff are refitted ("Landing order" below).
> 6.
> The builder could not use the user memory cap; it used a 6,000,000,000-byte address-space wrapper, peak 590,356,480 bytes.
> The runbook's launcher paths outside the clone and the project's external proof helper were not checked.
> Its logs are in `/tmp/lw45-proof` on the builder's machine and are not part of this set; the landing proof replaces them.

### READY_i45_land.md change 12 (replace; old sentences 1, new 2)

Old:
> - The derived Stage 4 launcher's refit and row B173 (the relay reads the old path literally; runbook `:7`).

New:
> - Row B173 (the relay reads the old path literally; runbook `:7`).
> The recorded Stage 4 launcher diff is refitted in this commit (lw45); the Stage 4 session runbook's derived-script hash literals are not (limit 4 of the two tests).

### READY_i45_land.md change 13 (replace; old sentences 2, new 5)

Old:
> Landings that come first or may:
> U4, item 49, item 25, item 7, round A, item 24, item 19.

New:
> Landed since s777a's base:
> U4 (`4128f4f`) and item 49 (`ebb6f68`); item 19 was already in `d563a51`.
> None of them changes a file of this set except the to-do.
> Land first, in this order: item 25 (`package_i25_on_item20.diff`), then item 7 (`package_i7_on_item25.diff`); item 45 lands behind them.
> Landings that may also come first and are not given: round A, item 24.

### READY_i45_land.md change 14 (replace; old sentences 4, new 4)

Old:
> **Did a line move?** `git diff --stat d563a51 M -- agents/safety/kill_switch.py agents/walk_forward_gate_io.py agents/watcher_agent.py agents/watcher_dispatch.py agents/watcher_loop.py chapter_13_orchestrator.py gate12_launch.sh tests/test_gate12_cleantree_admission.py tests/test_watcher_b109_loopback.py tests/test_why_report_flags.py docs/WATCHER_HALT_RUNBOOK.md tests/test_watcher_halt_persistence.py agents/__init__.py`.
> Empty: nothing moved; the hashes above hold.
> Not empty: in a fresh `git archive M` tree run `git apply --check -v --whitespace=error-all package_i45_land.diff`.
> On `d563a51` the only offsets are watcher_agent hunks 6-16 (+30), chapter_13 hunk 1 (+2) and why_report_flags hunk 1 (+32).

New:
> **Did a line move?** `git diff --stat ebb6f68 M -- agents/safety/kill_switch.py agents/walk_forward_gate_io.py agents/watcher_agent.py agents/watcher_dispatch.py agents/watcher_loop.py chapter_13_orchestrator.py gate12_launch.sh tests/test_gate12_cleantree_admission.py tests/test_watcher_b109_loopback.py tests/test_why_report_flags.py docs/WATCHER_HALT_RUNBOOK.md tests/test_watcher_halt_persistence.py agents/__init__.py docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff tests/test_stage4_miner_launch.py tests/test_why_report_auto.py`.
> Only `agents/watcher_dispatch.py` and `chapter_13_orchestrator.py` listed, and items 25 and 7 landed byte for byte as given: nothing else moved, and the hashes in both tables above hold.
> Anything else: in a fresh `git archive M` tree run `git apply --check -v --whitespace=error-all package_i45_land.diff`, then apply it and run `git apply --check -v package_lw45.diff`.
> With items 25 and 7 as given, the only offsets are watcher_agent hunks 6-16 (+30), chapter_13 hunk 1 (+8) and why_report_flags hunk 1 (+32), and lw45 has none.

### READY_i45_land.md change 15 (replace; old sentences 1, new 1)

Old:
> After `git apply`, a file whose hash differs from the table holds another landing's lines: name them, as the Gemini request did for B119 and item 20.

New:
> After `git apply`, a file whose hash differs from the tables holds another landing's lines: name them, as the Gemini request did for B119 and item 20.

### READY_i45_land.md change 16 (replace; old sentences 5, new 7)

Old:
> | item 19 | none (`scripts/outcome_known_backfill.py` and two tests); shares `docs/TODO_CONSOLIDATED.md` | to-do refit (step 3) only |
> | item 25 | `agents/watcher_dispatch.py`, `chapter_13_orchestrator.py` (from `docs/drafts/item25_gemini_r1_20261224/package_lg25.diff`); also `tests/test_watcher_safety_repairs.py`, which is on this proof list | Measured on its reviewed package: no hunk overlaps item 45's.
> Its dispatch hunks start at `:278`, after item 45's at `:98`; its Chapter 13 hunk at `:48` adds 3 lines before item 45's hunk, so that hunk moves by 3 more (offset +5 in all).
> Its reviewed package does not apply on `d563a51` (Chapter 13 `:48` fails after item 20), so its landing will be a refit this job has not seen: run step 1 after it lands.
> The proof then runs `tests/test_watcher_safety_repairs.py` as item 25 left it |

New:
> | U4, item 49, item 19 | landed (`4128f4f`, `ebb6f68`; item 19 in `d563a51`); none of this set's files but the to-do | to-do refit (step 3) only; measured: none of the 15 code and test paths changed since `d563a51` |
> | item 25 (given:
> `package_i25_on_item20.diff`) | `agents/watcher_dispatch.py`, `chapter_13_orchestrator.py`; also `tests/test_watcher_safety_repairs.py` (on this proof list) and the new `tests/test_watcher_trigger_approval.py` (added to it) | Measured: it applies on `ebb6f68` (Chapter 13 hunks 2-4 +9, hunk 5 +19) and no hunk overlaps item 45's.
> Its dispatch hunks start at `:278`, after item 45's at `:98`, so item 45's dispatch hunks move by 0; its Chapter 13 hunk at `:49` adds 3 lines before item 45's hunk.
> The proof runs `tests/test_watcher_safety_repairs.py` as item 25 left it |
> | item 7 (given:
> `package_i7_on_item25.diff`) | `chapter_13_orchestrator.py`; also the new `tests/test_u5_grading_output.py`, which imports Chapter 13 (added to this proof list) | Measured: it applies after item 25 (Chapter 13 hunks 2-3 +34); its hunk at `:48` adds 3 more lines before item 45's hunk, so item 45's Chapter 13 hunk lands at +8 in all |

### READY_i45_land.md change 17 (replace; old sentences 3, new 3)

Old:
> If it touches `agents/watcher_agent.py`, `tests/test_why_report_flags.py::test_argv_builders_unchanged` must find each of item 45's 16 `B97_HUNKS` exactly once (`:1325`): run that test after both land |
> | U4, item 49, item 7, item 24 | not given and not on main; unknown to this job | step 1.
> Item 49 (scored-survivor route) may touch `agents/watcher_agent.py` or `agents/watcher_loop.py` |

New:
> If it touches `agents/watcher_agent.py`, `tests/test_why_report_flags.py::test_argv_builders_unchanged` must find each of item 45's 16 `B97_HUNKS` exactly once (`:1325`): run that test after both land.
> If it changes `gate12_launch.sh`, the sum `e86463d2…` that this set lists and that `tests/test_stage4_miner_launch.py:43` pins no longer holds, so that test reds until its pin and the recorded Stage 4 diff are refitted on round A's launcher (`READY_lw45.md` point 6) |
> | item 24 | not given and not on main; unknown to this job | step 1 |

### READY_i45_land.md change 18 (replace; old sentences 4, new 4)

Old:
> **The to-do.** `todo_edit.diff` applies on `d563a51` only.
> Each earlier landing rewrites the "at this commit" line at the top, so `git apply --check todo_edit.diff` will then fail.
> Redo by hand: the earlier landing's "at this commit" becomes "at `<its sha>`", fill its landing hash where a row says "this commit", and add this set's top line and the row B97 change unchanged.
> `git diff d563a51 M -- docs/TODO_CONSOLIDATED.md | grep '^[-+]| B97 '` empty means row B97 itself is untouched.

New:
> **The to-do.** `todo_edit.diff` applies on `ebb6f68` only (to-do after it `76b23773…`): it makes item 49's "at this commit" line "at `ebb6f68`", fills `ebb6f68` into row B204 ("DONE this commit"), adds this set's top line and changes row B97.
> Items 25 and 7 land first and each rewrites the "at this commit" line at the top, so `git apply --check todo_edit.diff` will then fail.
> Redo by hand from `ROWS_i45.md`: the earlier landing's "at this commit" becomes "at `<its sha>`", fill its landing hash where a row says "this commit", and add this set's top line and the row B97 line as given there.
> `git diff ebb6f68 M -- docs/TODO_CONSOLIDATED.md | grep '^[-+]| B97 '` empty means row B97 itself is untouched.

### READY_i45_land.md change 19 (replace; old sentences 1, new 2)

Old:
> **The Gemini ledger.** `exchange/gemini_ledger_i45_on_d563a51.diff` applies on `d563a51` (the relay's own `exchange/gemini_ledger_i45.diff` does not: it was made when X-B179 was the last row).

New:
> **The Gemini ledger.** `exchange/gemini_ledger_i45_on_d563a51.diff` applies on `d563a51` and still on `ebb6f68` (`docs/exchange/GEMINI_LEDGER.md` is unchanged between them;
> `git apply --check` exit 0; the relay's own `exchange/gemini_ledger_i45.diff` does not: it was made when X-B179 was the last row).

### READY_i45_land.md change 20 (replace; old sentences 1, new 1)

Old:
> Item 45 is ready to land on `d563a51` after the targeted proof in `PROOF_LIST_i45.md` (not run here), in two commits: the exchange commit (request, review, ledger line, the three records the request cites), documents only, then the landing commit, which holds `agents/watcher_agent.py` and `gate12_launch.sh` and is therefore the owner's by hand (`landing_paths.txt`).

New:
> Item 45 is ready to land on `ebb6f68` behind items 25 and 7 after the targeted proof in `PROOF_LIST_i45.md` (not run here), in two commits: the exchange commit (request, review, ledger line, the three records the request cites), documents only and as s777a gave it, then the landing commit, which holds item 45's package, lw45's three paths and the to-do, and holds `agents/watcher_agent.py` and `gate12_launch.sh` and is therefore the owner's by hand (`landing_paths.txt`: 33 paths, 2 by hand).

### READY_i45_land.md change 21 (insert; old sentences 0, new 1)

Old:
> (none)

New:
> The reading of the two tests by a Claude agent that wrote neither (l093a): <LEAD: l093a>

### READY_i45_land.md change 22 (replace; old sentences 2, new 2)

Old:
> `d563a51064f0a79ba02ec68036d72ff247b42652`.
> Proof and scratch folders: none.

New:
> `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`.
> Proof and scratch folders: none (s799a's `/tmp/s799a.*` trees removed).

22 changes in READY_i45_land.md.

## PROOF_LIST_i45.md

### PROOF_LIST_i45.md change 1 (replace; old sentences 1, new 9)

Old:
> # M1 item 45 landing: targeted proof list (s777a)

New:
> # M1 item 45 landing: targeted proof list (s777a, brought up to date by s799a)
> Base:
> `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`, with items 25 and 7 landed first (s777a's base was `d563a51064f0a79ba02ec68036d72ff247b42652`).
> **121 test files, one job each** (s777a's 119, and two that items 25 and 7 add; section "Added by s799a").
> **Not run here**: neither s777a nor s799a runs a test.
> The proof and its results are the finisher's.
> BASE for this proof is the main on which items 25 and 7 have landed, or a docs-only commit after it, such as this set's exchange commit (proof routine item 2); the sentence below that names `d563a51` as BASE is s777a's and is replaced by this one.
> **Original text of s777a follows** (with rows 81 and 118 changed and rows 120 and 121 added by s799a).
> s777a:

### PROOF_LIST_i45.md change 2 (insert; old sentences 0, new 11)

Old:
> (none)

New:
> ## Added by s799a (lw45; items 25 and 7 under item 45)
> Made on a `git archive ebb6f68` tree with item 25's, item 7's, item 45's and lw45's packages applied, in that order.
> - **The test files lw45 adds or changes:** `tests/test_stage4_miner_launch.py` (row 81) and `tests/test_why_report_auto.py` (row 118).
> Both were already on the list by search A; their rows now carry lw45's numbers. lw45 adds no test file.
> Its third path, `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff`, is named by no other test file (`/bin/grep -rlE 'stage4_miner_launch|test_why_report_auto|test_stage4_miner_launch' --include='*.py' --include='*.sh' .`: the two tests and four proof scripts under `docs/drafts/`, which are not test files).
> - **Because items 25 and 7 stand under item 45:** search A run again with lw45's names added finds two test files that are not on `ebb6f68` and that name item 45's changed paths:
> `tests/test_watcher_trigger_approval.py` (item 25; row 120) and `tests/test_u5_grading_output.py` (item 7; row 121).
> The other new matches were helpers, fixtures, mutant runners and draft copies, which this list leaves out as s777a did.
> Forms by `def test_` (†), not collected here.
> - `tests/test_watcher_safety_repairs.py` (row 117) is changed by item 25 and runs as item 25 left it.
> - Items 25's and 7's other test files (`tests/test_u5_verifier_chain.py`, `tests/test_u5_verifier_release_output.py`) name none of item 45's paths; they belong to those items' own proofs.

### PROOF_LIST_i45.md change 3 (replace; old sentences 1, new 1)

Old:
> - **Run the 115 files that are not VM101-only on the Kamrui**, where no WATCHER runs, so its `/tmp/agent_halt` is not a live stop.

New:
> - **Run the 117 files (s777a: 115) that are not VM101-only on the Kamrui**, where no WATCHER runs, so its `/tmp/agent_halt` is not a live stop.

### PROOF_LIST_i45.md change 4 (replace; old sentences 1, new 4)

Old:
> | 81 | A | `tests/test_stage4_miner_launch.py` | script † | Kamrui or VM101 | 1 | `/tmp/agent_halt:6` | HALT: uses a stand-in `agent_halt_standin` in its own folders (`:130`, `:171`); docstring `:6` says the real flag is never created, opened or removed.

New:
> | 81 | A | `tests/test_stage4_miner_launch.py` | script † | Kamrui or VM101 | 0 | `~/venvs/torch/bin/activate:183` (text it looks for in the launcher) | HALT:
> P10 uses a stand-in `agent_halt_standin` in its scratch tree (`:135`, `:176`);
> P11 sets `TFM_WATCHER_HALT_PATH` to a scratch lasting flag in the child's environment only and points a copied kill switch's `LEGACY_HALT_PATH` at a scratch file (`:190-198`); the real `/tmp/agent_halt` is no longer named.
> CHANGED by lw45: the builder's run gave 25 of 25 with items 25 and 45 (`READY_lw45.md`).

### PROOF_LIST_i45.md change 5 (replace; old sentences 1, new 3)

Old:
> `halt_file` under its root (`:1145`, `:1349`).

New:
> `halt_file` under its root (`:1153`, `:1360`); its driver removes `TFM_WATCHER_HALT_PATH` and `TFM_WATCHER_HALT_LEGACY` from its own environment (`:1130-1131`).
> Sends no real message (row B108, gate `W2.no_real_sender`).
> CHANGED by lw45: the builder's run gave exit 1, 20 of 24, 17 of 21 faults killed, `W2.installed_hook` green; three model-runner checks and `W2.owner_patch` red before and after (`optuna` missing in its children).

### PROOF_LIST_i45.md change 6 (insert; old sentences 0, new 7)

Old:
> (none)

New:
> | 120 | A (item 25) | `tests/test_watcher_trigger_approval.py` | pytest † | Kamrui or VM101 | 0 | none | NEW with item 25, not on `ebb6f68`; imports `agents.watcher_dispatch` and `agents.watcher_loop` (`:10`, `:24`).
> HALT:
> `halt_file="custom.halt"` in a stand-in config (`:29`); not read further.
> Added by s799a |
> | 121 | A (item 7) | `tests/test_u5_grading_output.py` | pytest † | Kamrui or VM101 | 0 | none | NEW with item 7, not on `ebb6f68`; imports `chapter_13_orchestrator` (`:235`, `:349`, `:360`).
> Names no halt path.
> Added by s799a |

### PROOF_LIST_i45.md change 7 (insert; old sentences 0, new 5)

Old:
> (none)

New:
> - **Changed by lw45, compare with the builder's numbers, not with BASE** (added by s799a;
> `READY_lw45.md`, "Whole-file runs", on `4128f4f` with items 25 and 45, not item 7):
> `tests/test_stage4_miner_launch.py` exit 0, 25 of 25 (BASE runs the old file against the launcher before item 45, so its numbers do not compare; the new file on item 25 alone gave the builder 12 of 25);
> `tests/test_why_report_auto.py` exit 1, 20 of 24, 17 of 21 faults killed, `W2.installed_hook` green, the three model-runner checks and `W2.owner_patch` red as before (`optuna`).
> A red there outside those four, or `W2.installed_hook` red, is new.

7 changes in PROOF_LIST_i45.md.
