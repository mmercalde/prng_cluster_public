# READY · Step 2 suites: fixed baseline 435a46b, refuse a baseline that holds item 4 (2026-11-29)

Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-102245-s12j_testbase`, detached at main `4135951`. Test code only. No commit, no push, no pipeline, no relay, no GPU (`CUDA_VISIBLE_DEVICES=""`), no rig, no ssh. Nothing was written under the host `/dev/shm`: every suite ran in a private tmpfs `/dev/shm` (`testbase_logs/shmjail.sh.txt`).

## Prior record

**Searches run** (from this worktree, `4135951`):

    /bin/grep -rln -E "STEP2_TEST_BASE|merge-base HEAD main|G-F5-HEAD-RED" \
      docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
      docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md \
      docs/exchange/ docs/drafts/
    /bin/grep -n -i -E "stale baseline|test baseline|STEP2_TEST_BASE|c2 suite" \
      docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md

Plus the item 4b fix 1 report, which is not in this tree:
`~/tfm_worktrees/sub/20261129-090324-s12i_item4bfix1/docs/drafts/item4_v1/READY_ITEM4B_FIX1_20261129.md`.

**Documents found:**
- `READY_ITEM4B_FIX1_20261129.md` (4b fix 1 worktree), §4 lines 140-150 and 170, and Prior record line 48. These lines record that c2 `G-F5-HEAD-RED` is red on `4135951` because `merge-base HEAD main` is now `4135951`. They also record that reach is red only through `G9.c2_suite`, and that both pass with `STEP2_TEST_BASE=435a46b`. That report left the repair out of its scope.
- `docs/drafts/anchor_v1/READY_SCREEN_TEST_BASE_PIN_20261124.md`. It records the same problem in the Step 1 screen suites and the same fix: pin a pre-change base, keep an env override, and refuse a base that already holds the change. This report follows that pattern.
- `docs/drafts/item4_v1/{sync,fix1,fix2}_logs/c2.txt` are earlier c2 runs. Each printed `base 435a46be…`, set by `STEP2_TEST_BASE`.
- Nothing in `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange/`, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*` or `*_AUDIT.md`.

**Labels:**

| Item | Label |
|---|---|
| c2 red on `4135951` from its stale default baseline | ALREADY RECORDED (`READY_ITEM4B_FIX1_20261129.md` §4) |
| Reach red only through G9 | ALREADY RECORDED (same, line 140) |
| Fixed default 435a46b in c2, refusal of a base that holds item 4 | NEW (the same pattern as `READY_SCREEN_TEST_BASE_PIN_20261124.md`) |
| Reach hands its baseline to c2 and stops when P0 fails | NEW |
| c1 needs no change | NEW (finding, below) |

**Not searched:** the host, the ser8 archives, the private repository, and project files that are not in the repository.

## What changed (test code only)

**`tests/test_step2_worker_c2.py`**
- `base_ref()` (lines 74-114): the default baseline is now `DEFAULT_BASE = "435a46b"`, not `merge-base HEAD main`. `STEP2_TEST_BASE` still overrides it.
- The suite now refuses the baseline (SystemExit, rc 1, with a message starting `REFUSED:`) in two cases:
  - the ref does not resolve to a commit;
  - the ref already holds item-4 code. That means any of: `utils/step2_config.py` exists; `scorer_trial_worker.py` holds the F5 fix line `# Ch3 audit F5 / N1: was unassigned here` (this is mutant M1's anchor); or it holds the F14 fix `allow_fallback=False, return_format='array'` (mutant M2's anchor).
- The suite reports the full sha. The module docstring and the start-up line are updated.
- No gate or mutant was changed.

**`tests/test_item4_step2_reach.py`**
- `BASELINE_REV` is `$STEP2_TEST_BASE`, else `DEFAULT_BASELINE_REV = "435a46b"` (it was already 435a46b). `--baseline-rev` still overrides both.
- When `P0.baseline_is_pre_item4` fails, the suite now records the gate as FAIL and then stops with `REFUSED:`. Before, it ran on for about 4 min.
- `G9.c2_suite` passes `STEP2_TEST_BASE=<baseline-rev>` to c2, so both suites compare against the same old code.
- The docstring is updated. No gate or mutant was changed.

**`tests/test_step2_launcher_c1.py`: unchanged.** It does not use git and has no baseline. Its fixture is built from this tree (`tests/test_step2_launcher_c1.py:136-172`). "BASE" appears only in a comment at `:180` and in K-LEGACY's docstring (`:434-437`). This pattern does not apply to it.

**Source of the reach copy:** main `4135951`. `~/tfm_worktrees/_land_item4b_v1/tests/` holds only `test_item4b_input_binding.py` (see its `FILES.txt`), so it has no reach copy to use.

## Proof

Fresh clones of `~/distributed_prng_analysis` at `4135951`, with the two test files copied in and `STEP2_TEST_BASE` unset. The suites ran one at a time (`testbase_logs/run_proof.sh.txt`, `summary.txt`). Clone state is in `clone_head.txt` and `clone_item4b_head.txt`.

| Run | Clone | Result | rc | Log |
|---|---|---|---|---|
| c2 | `4135951` | 10/10 gates, 10/10 mutants killed; base `435a46be…` | 0 | `plain_c2.txt`, `final_plain_c2.txt` |
| c1 | `4135951` | 18/18 cases, 14/14 mutants killed | 0 | `plain_c1.txt` |
| reach | `4135951` | 80/80 gates (27 mutant rows, all KILLED); P0, G9.c1, G9.c2 PASS; 248 s | 0 | `plain_reach.txt` |
| c2 | `4135951` + item 4b set | 10/10, 10/10 | 0 | `item4b_c2.txt`, `final_item4b_c2.txt` |
| c1 | `4135951` + item 4b set | 18/18, 14/14 | 0 | `item4b_c1.txt` |
| reach | `4135951` + item 4b set | 80/80 (27 mutant rows, all KILLED); 267 s | 0 | `item4b_reach.txt` |
| c2, `STEP2_TEST_BASE=4135951` | `4135951` | REFUSED: holds `utils/step2_config.py`, the F5 line and the F14 line | 1 | `refuse_c2_env.txt`, `final_refuse_c2_env.txt` |
| c2, `STEP2_TEST_BASE=nosuchref` | `4135951` | REFUSED: not a commit | 1 | `refuse_c2_badref.txt` |
| reach `--baseline-rev 4135951` | `4135951` | P0 FAIL, then REFUSED | 1 | `refuse_reach_arg.txt` |
| reach, `STEP2_TEST_BASE=4135951` | `4135951` | P0 FAIL, then REFUSED | 1 | `refuse_reach_env.txt` |
| Control: main's old c2, no env | `4135951` | 9/10, `G-F5-HEAD-RED` "HEAD did not raise" (the red this fixes) | 1 | `control_old_c2.txt` |

- The item 4b set was copied from `~/tfm_worktrees/_land_item4b_v1`: `full_scoring_worker.py`, `generate_step3_scoring_jobs.py`, `meta_prediction_optimizer_anti_overfit.py`, `run_step3_full_scoring.sh`, `utils/step2_config.py` and `tests/test_item4b_input_binding.py`. I did not run the 4b suite itself; it was out of scope.
- The `final_*` c2 runs used the final file. That file has one docstring-only edit made after the main run ("exit 2" became "SystemExit, rc 1"). No code changed in that edit.
- Host `/dev/shm/prng`: absent before and after (`host_shm_before.txt` and `host_shm_after.txt` have the same sha256).

## Landing list (sha256; changed vs `4135951`)

    e175144b8419be425ed699a1be9ea3fc70793e260bede480065070fa5659cda0  tests/test_item4_step2_reach.py
    47ccf0e4ee53bcca792894de802b353e08f9a2565aa29c75020a01a26508410f  tests/test_step2_worker_c2.py
    (this file)                                                        docs/drafts/item4_v1/READY_TESTBASE_20261129.md
    docs/drafts/item4_v1/testbase_logs/ (23 files, sha256 below)

Unchanged: `456312aad838fa83d3eaf210653c1ec693a3e6a8fbb214f824e6eef891a331d3  tests/test_step2_launcher_c1.py`.

Diff of both test files: `testbase_logs/tests.diff` (56 insertions, 13 deletions).

Evidence `testbase_logs/`:

    abfeb1e6ed66ddae9e6157182f44a51d8f6981d4b173074ba893d1e7b831abbe  clone_head.txt
    db9c2314f24e13a12ebb105be25383c25ae19d6700e5c4d8d926101d7b8cbb0c  clone_item4b_head.txt
    59a283b393e6c87eaad5d55862f6eac025ee94d416b9d3cb4fe6708b725fa954  control_old_c2.txt
    ec823e732148fee1ec61d5fa9c25869ba5ddd7651b4b1f18651145b008e02024  final_item4b_c2.txt
    949f2541292a1922199e42694ed70e908eb07afe246b4b99aa3f0dd89b2feb14  final_plain_c2.txt
    8353df98cb8a6aa1a062fe3d394cabecfceed7adc5174f16ae3a792d0797356d  final_refuse_c2_env.txt
    cdfbd411fa3ad2df87be8cf574ff65b9cbcca2d34db194374f4346139ab840c0  host_shm_after.txt
    cdfbd411fa3ad2df87be8cf574ff65b9cbcca2d34db194374f4346139ab840c0  host_shm_before.txt
    579e9eac4468571d9cba2a5a0f19916b57df7f56ac83282f866921dfd2261cd3  item4b_c1.txt
    603c1ec9662b1e8b06565671f34e03b7921b560ca8616d2a755a2373fe1ec6de  item4b_c2.txt
    4725f79199461161441366f06e06268209d7fe1a3d4312e549f5d927e3a782ff  item4b_reach.txt
    08a03ec9850b90fb10d5d4625c5a1d246cb1adf70efd14f4d6014002599ce927  plain_c1.txt
    a4536291deef8f6001bd688d48cd3fa4788567a2fa7a6b7dbf2a3908464bf137  plain_c2.txt
    8061b6e2696b8180a226c00353a5a46d61f8b20e05a5a07ea0ffe6096f1a079c  plain_reach.txt
    e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  proof_nohup.txt  (empty)
    09bc72d6dc166847f1d22df561096f88343d262c29dabe72bfed2000ae99e92f  refuse_c2_badref.txt
    8353df98cb8a6aa1a062fe3d394cabecfceed7adc5174f16ae3a792d0797356d  refuse_c2_env.txt
    b655941e8162ad8a6f560dfd12daeffb46a5292700d0675e887f5a4ab075c7c0  refuse_reach_arg.txt
    b655941e8162ad8a6f560dfd12daeffb46a5292700d0675e887f5a4ab075c7c0  refuse_reach_env.txt
    18aa6187ae56498e82349647b3bd1e7f07ad3c9e0e882a04316b9d3d6c164709  run_proof.sh.txt
    79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2  shmjail.sh.txt
    dc8ce04c81c82adafb707ae79722d6079fbce86ce6babef2eba63508da4ab09f  summary.txt
    5fd165f0ac014279255fc06e295542417d133b9cc2a5da7b3183495a1f35d98b  tests.diff

## Notes

- `--git-root` in reach still only changes where reach's own archive is read from. c2 always reads its baseline from its own tree. If the ref is missing there, c2 now refuses with a clear message instead of passing or failing silently.
- Scratch is left in `/mnt/scratch/tmp_testbase/` (two clones, logs). It is not needed after landing.
