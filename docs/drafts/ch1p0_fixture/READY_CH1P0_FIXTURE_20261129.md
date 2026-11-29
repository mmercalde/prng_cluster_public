# READY — chapter1_p0 synthetic dataset fixture (2026-11-29)

Team Alpha task agent. Base: main `435a46b`. Test code only; no production file changed.
Nothing committed, pushed or launched. No GPU (`CUDA_VISIBLE_DEVICES=""` on every run), no rig, no ssh.

## Prior record

**1. Searches run** (worktree at `435a46b`), query `chapter1_p0|test_chapter1_p0_corrections|CHAPTER_1_P0`:

```
/bin/grep -rlE "$Q" <scope>   for each scope:
  docs/PROJECT_FILE_CATALOG.md  docs/TB_RULING_*  docs/TB_RULING_REQUEST_*  docs/PROPOSAL_*
  docs/CHAPTER_*  docs/*_AUDIT.md  docs/TODO_CONSOLIDATED.md  docs/BACKLOG.md  docs/LEADS.md
  docs/exchange/
/bin/grep -nE "four of these twelve|reachable GPU fleet" docs/*.md
```
Plus a read of the AC7 logs in the main tree (read only):
`logs/ac7_baseline_205ae84/logs/test_chapter1_p0_corrections.log`,
`logs/ac7_final/logs/test_chapter1_p0_corrections.log`, and `dataset_provenance/` there.

**2. Documents found**

| Where | What it records |
|---|---|
| `docs/TODO_CONSOLIDATED.md:45`, `:99` | `chapter1_p0` 8/12→10/12, cause not established, tagged NONE |
| `docs/SESSION_CHANGELOG_20260822_WINDOW_ANCHOR_BRIEF_I.md:72-74` (CL0822A AC7) | the same, "not credited to this work" |
| `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:2226-2246` | "four of these twelve arms depend on a reachable GPU fleet"; 8/12 when rigs down, 12/12 when up |
| `docs/SESSION_CHANGELOG_20260802_CHAPTER_1_AND_2_CLOSURE.md:192` | the same fleet dependence |
| `docs/PROJECT_FILE_CATALOG.md:772` | suite listed as 12/12 |
| `docs/CHAPTER_2_BIDIRECTIONAL_SIEVE.md:1374`, `:1389`; `docs/exchange/to_beta/X-STEP1-SEARCH-CODE_R1_...md:15` | mentions only, no ruling on this subject |

No TB ruling, proposal, audit, BACKLOG or LEADS entry decides this subject.

**3. Labels**

| Item | Label |
|---|---|
| Suite fails in a fresh clone (6/12) for lack of `daily3.json` / `daily3_current.json` | NEW (as a fresh-clone fact; the brief's evidence log) |
| Four CLI arms depend on the live fleet | ALREADY RECORDED — `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:2226-2246` |
| Cause of 8/12→10/12 | ALREADY RECORDED as open (TODO :45); explained below |
| The old harness, in the live tree with rigs up, ssh-verified all rigs and built the real coordinator | NEW (measured from provenance files, below) |
| Fixture change itself | NEW |
| Nothing here changes a ruling | — |

**4. Not searched:** the host, ser8 archives, the private repository, project files not in the repo.

## The problem (measured)

At `435a46b`, unmodified test, fresh clone: **6/12, rc 1** (`clone_435a46b_before.log`). Two causes:

- CLI arms passed `--lottery-file daily3.json` with `cwd=_ROOT` (old `tests/test_chapter1_p0_corrections.py:129-135`).
  No pointer beside it, so P0.5 refused: `miner/dataset_authority.py:500-507` via `window_optimizer.py:2103-2115`.
  This failed G-FLAG, G-STRATEGY, M1, M2.
- The metadata runs passed `lottery_file="daily3.json"` (old `:430-431`), opened relative to cwd at
  `window_optimizer.py:1263`, which gave `FileNotFoundError`. This failed G-METADATA and M3.

## The fix (test code only)

`tests/test_chapter1_p0_corrections.py`:

- `_fixture()` (`:158`) builds a synthetic publication in a temp folder: 200 seeded synthetic draws
  dated 2001, a version file `daily3-<stamp>Z-<sha12>.json`, a byte-identical alias `daily3.json`,
  and a schema-1 pointer `daily3_current.json`. The shape is copied from
  `tests/test_s172_phase6_p05_dataset_authority.py:67` (`make_publication`) and
  `tests/test_step0_trse_repair.py:1304` (`make_pub`). It is accepted only if
  (1) `scripts/verify_dataset_publication.py` `verify()` returns `PASS`, and
  (2) `miner.dataset_authority.resolve_dataset_path(alias)` resolves **through the pointer**
  to the fixture's version and sha256.
- CLI runs (`_cli_dataset_args`, `_run_cli` `:240`) use `--lottery-file <fixture>/daily3.json`, so the real P0.5 pointer path runs.
  They also pass `--execution-set-nodes localhost`, so the set is one local node: no ssh, no rig.
  cwd is an empty temp folder with no `distributed_config.json`. A run that gets past dispatch therefore
  dies in `MultiGPUCoordinator(config_file="distributed_config.json")` (`window_optimizer.py:936`,
  `coordinator.py:301`), after both markers and before any sieve. This makes the old comment
  ("killed itself on a bogus config path") true for the first time.
- `_assert_dispatched_on_fixture` (`:263`) is new evidence, added to the 4 dispatching arms (`:313`, `:330`,
  `:406`, `:422`). P0.5 must have frozen the **fixture** version path, and the run must have stopped
  at coordinator construction (rc≠0, COORDINATOR_MARKER present).
- Metadata runs (`:572-574`) use the fixture's frozen version path, with cwd set to a temp folder.
  So `train/holdout_history.json` and the coverage row in `prng_analysis.db` land in temp,
  not in the folder that started the test. New evidence: the split counts must match the fixture's 200 records.

**Strictness:** every old assertion is still there with the same condition (`git diff`: removed lines are only
call-site arguments and two message strings, now with the output tail appended). 9 assertions added.

## Proof

| Run | Result | Log (this folder) |
|---|---|---|
| Fresh clone of `435a46b`, test unmodified | 6/12, SENTINEL FAIL, rc 1 | `clone_435a46b_before.log` |
| Same clone, fixed test copied in | **12/12, SENTINEL PASS, rc 0** | `clone_435a46b_after.log` |
| This worktree | 12/12, PASS, rc 0 | `worktree_after.log` |
| Main-tree-like layout (clone + synthetic decoy `daily3.json`/version/`daily3_current.json` at root, copy of the live `dataset_provisioning.json`, sentinel `train/holdout_history.json`) | 12/12, PASS, rc 0; all 6 root files sha256 unchanged; no `prng_analysis.db` created at root | `mainlayout_after.log`, `mainlayout_root_files.sha256`, `make_decoy.py.txt` |

**Each arm reaches its check (evidence):**
- `probe_cli.log`: the clean bayesian run prints `[EXEC-SET] ... nodes=['localhost'] ... remote=False`, the
  pointer resolution `pub/daily3.json → pub/daily3-20261129T000000000000Z-3d53922b9241.json`,
  `dataset FROZEN ... 200 records at <fixture>`, the DISPATCH banner, `Initializing 26-GPU coordinator`, then
  `FileNotFoundError: 'distributed_config.json'`, rc 1. The flag and random runs stop at their diagnostics (rc 2).
- P0.5 provenance from every run (main-tree-like and worktree): `fleet=[('localhost','PASS')]`,
  frozen path = the fixture. No rig was contacted.
- **Mutants killed by their real gates** (`probe_kill.log`, `probe_kill.py.txt`). Each behavioural gate was run
  against its mutant and went RED. M1 by G-FLAG ("fail-closed diagnostic missing"), M2 by G-STRATEGY
  ("--strategy random: diagnostic missing"), M3 by G-METADATA ("unresolvable thresholds were invented ...
  0.72 / 0.81"). M4, M5 and M6 already run their gate inside the test.

## TODO :45 — the 8/12 → 10/12 cause

The cause is now clear: **rig reachability at P0.5**. Nothing in the code changed it.
- Baseline (`logs/ac7_baseline_205ae84/...log:153-156`): `FAIL BEFORE DISPATCH — 1 of 4 node(s) did not pass:
  [UNAVAILABLE] node rrig6600 (192.168.3.122) ... No route to host`. That failed G-FLAG, G-STRATEGY, M1 and M2, giving 8/12.
- Final (`logs/ac7_final/...log`, ended 2026-08-21 21:29:04 -0700): three main-tree provenance files,
  `dataset_provenance/window_opt_java_lcg_bayesian_{148578,148828,149026}.json`, written at 21:25:01, 21:25:32 and 21:25:59.
  Each shows `fleet_status PASS` for localhost, rrig6600, rrig6600b and rrig6600c, with `remote_execution True`.
  The fleet was up, so both gate clean controls passed: 10/12. M1 then timed out at 180 s (log :159).
  It has no `--trials`, and the default is 50 (`window_optimizer.py:1617`). M2 failed in about 5 s and left no provenance. Its blob was not kept, so its cause is UNVERIFIED.
- This matches what is already recorded at `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:2226-2246` (fleet-dependent arms).
- **Fact worth Michael's attention:** in the live tree with rigs up, the old harness ssh-verified all
  three rigs (provenance above) and then built the real coordinator against the real `distributed_config.json`.
  Each clean control ran about 30 s past the gate. Whether sieve jobs were dispatched to GPUs is UNVERIFIED,
  because the subprocess output was not logged. The fixed harness can no longer do either.

Suggested TODO edit (owner's call): close :45 / :99 with "cause: P0.5 fleet reachability (AC7 baseline log :153-156;
final provenance 148578/148828/149026); harness made fleet- and tree-independent 2026-11-29."

## Residue and notes

- The CLI runs still write `dataset_provenance/window_opt_*.json` under the repo root, at
  `miner/dataset_authority.py:1213` (repo_root comes from the module path, and the CLI cannot redirect it). The folder is git-ignored (`.gitignore:41`).
  It was already written before this fix. I removed the 11 files my runs left in this worktree; each named a fixture path.
- The `*.log` evidence files are git-ignored (`.gitignore` `*.log`) and need `git add -f` to land.
  The probe scripts are saved as `.py.txt`, so no stray untracked `.py` trips Phase-4 Gate 22.
- Not run: the full suite battery (per the agent rule: only the touched suite), and Beta review.

## Landing file list

| File | sha256 |
|---|---|
| `tests/test_chapter1_p0_corrections.py` | `cdac2c0001cc6b57055538e65d1174e567eab5bcd777769da2429ae8a855509c` |
| `docs/drafts/ch1p0_fixture/READY_CH1P0_FIXTURE_20261129.md` | (this file) |
| `docs/drafts/ch1p0_fixture/clone_435a46b_before.log` | `481ecdb356721005b5e15a7cf9a77245969d264ddc957462e502339d445ad853` |
| `docs/drafts/ch1p0_fixture/clone_435a46b_after.log` | `9949beba781e8dd48480db46ca8ad276ab4d3bfc17563ee3827b817647b2678f` |
| `docs/drafts/ch1p0_fixture/worktree_after.log` | `71c8c459dacc219a2d5854e993dccb7c53496f115490c6c6214bb6af64fb840d` |
| `docs/drafts/ch1p0_fixture/mainlayout_after.log` | `dac05e9d80922d49ea16b309f978820e3cd4f8d29fb5fe81f8b8c056900624d3` |
| `docs/drafts/ch1p0_fixture/mainlayout_root_files.sha256` | `3102a4c795f8549a59b4865d04ba700f3bbf760022ed478bf44c5a3b4d97c625` |
| `docs/drafts/ch1p0_fixture/probe_cli.log` | `3c7e04cfb6296c5a1669c198675cc6f5d35e3e898ed1585c3378a88767ebf230` |
| `docs/drafts/ch1p0_fixture/probe_cli.py.txt` | `50ff055681bad64ec5500fc83e8e1d221eaac4ec36e853ab6c9392d982864ec7` |
| `docs/drafts/ch1p0_fixture/probe_kill.log` | `ad0167388aae8801c82032393c6fb2a2c74f0226d234488b3564cab44ce73398` |
| `docs/drafts/ch1p0_fixture/probe_kill.py.txt` | `0ae4d9545fc2f2122a4a84d1b1abaeb4c078bb89a44d87cf3ed23992265be32c` |
| `docs/drafts/ch1p0_fixture/make_decoy.py.txt` | `ba8fa9747ea1b99d5f3ab50705ac43d7ce6daccb8c54d7c3cafadb5ed7ee602e` |
