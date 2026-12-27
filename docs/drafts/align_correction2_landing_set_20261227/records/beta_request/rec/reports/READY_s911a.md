# READY s911a: Correction 2, the practice loop with the setting on (partial)

## Prior record
- Search, worktree at `c46c784`: `grep -rlE "sequence_alignment|s909a|s911a"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. No hits; Correction 2 is not on main yet. The record is in the inputs (`READY_s909a.md`, `PATH_TABLE_lead.md`).
- The loop with the setting on, which s909a owed: **ALREADY RECORDED** (`READY_s909a.md` §4, "Not run"). The way to run item 54 in an archive tree (below): **NEW**. Item 54's clone stand-in lacks what the setting needs: **NEW**, a test limit, not a program fault.
- Not searched: git history, the hosts, ser8, the private repository, project files outside the repository.

**What TFM can now be shown to do:** in a practice set up with `--sequence-alignment practice` through the real set-up (`run_practice_loop.py setup`), on a one-session stream, the real loop plays 8 draws. It makes a retrain whose Steps 3 and 5 run in a clone that finds the setting through its source, puts that retrain live, and plays 4 more draws. Every draw is sealed, graded and released once. Every seal and every target handed to Step 6 is the next day, midday.

Base: c46c784fb880eb72223a8e38894a52376277cadf. Tree: `git archive` + row/2, row/3, row/5, `package_s909a.diff`, `console_limitation.diff`, all clean. Inputs: `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0. Proof and scratch folder: `~/s911a_work` on the Kamrui, removed at the end. Peak memory 0.57 GB. No process was killed. Nothing was refused.

**How item 54 ran without a checkout.** s909a's blocker was that set-up needs `git ls-files` and a `.git`. The test tree gets a one-line `.git` file. The environment (`logs/gitenv_used.sh`) points it at this worktree's git directory with a **private index and object folder**: `git read-tree HEAD` then `git add -A`, no commit. The worktree's HEAD and index were checked unchanged afterwards. A probe run of item 54's `test_three_retrains_in_the_loop` **passes** in the package tree (246 s).

**The new file, `tests_s911a.diff` (3 tests, 3 passed, 38 s).** It imports `played`, `Played` and `practice_setup` (with `copy_test_programs`) from item 54. It adds 5 things, each marked in the code:
1. The set-up gets `--sequence-alignment practice`.
2. The spec gets one session.
3. The stand-in Step 5 record names the rule, as the real Step 5 does (`:5208`).
4. The first model's recipe is made as if in an aligned folder.
5. The clone stand-in gets `utils/sequence_alignment.py` and a marker naming its source, as the real `make_loop_workspace create` does.

Without 4 and 5 the retrain is refused ("recipe has changed" / "the clone holds other programs"). That refusal comes from item 54's stand-ins, not from the package.

Planted faults, both red as expected:
- (a) the first model's record without the setting: set-up refuses with "must both have sequence_alignment practice";
- (b) the setting lost on the road to the retrain (`_alignment_root` no longer finds the source).

**Not done in this job (time; ordered in the brief):**
- Sealed numbers against the rule by a plain loop: item 54's Step 6 is a stand-in, so the pool numbers are made up. This needs the real Step 6 with a loadable model and a real Step 3 run on survivors whose counts match the walk. Not built.
- Control pools, attribution, the console import and ranking, Step 6's command-line refusal, off-versus-base files.
- `tests/test_practice_loop_item54.py` whole (74 tests; one passed, the rest were not run).
- `node` is not installed, so the page sentences were not run.

**`owed_step5_s911a.py` (51 lines, for SER8).** Command: `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY python3 owed_step5_s911a.py <aligned practice workspace>`. Everything but the fit was tried with `--dry` against the learner of this test: it printed "aligned workspace: True" and both commands. Still unverified: whether `--trials 1 --k-folds 2 --device cpu` is accepted, and whether made-up feature values are enough for the fit.

Faults found in programs: 0.

LOOP WITH THE SETTING ON: draws played 8, retrains live 1, numbers compared 0, different 0 (not run: Step 6 is a stand-in); next draw right at each place yes for TFM's seal and the loop's context, control pools not run; setting in the retrain's clone yes (through the clone stand-in given a marker as the real create writes); control pools and attribution there no (not run); console ranking begins with the sealed pool not run; page sentences not run (no node); Step 6 refusal not run; off same as without the package not run; planted fault caught yes (2 of 2); item 54's file 1 of 74 run, 1 passed; faults found in programs 0; test sum 060c6cba37ec
