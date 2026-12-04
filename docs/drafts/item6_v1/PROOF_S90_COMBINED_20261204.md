# PROOF s90p: combined landing of s90a + s90b + s90c + s90d, fresh-copy proof (2026-12-04)

Task s90p-proof. No product code written, nothing fixed. Nothing committed, pushed or launched. No
pipeline, no relay, no GPU, no rig, no ssh, no real draws. Every suite ran CPU only under its own stubs.

## Verdict

**FAIL: A has one failure that B does not have.** `tests/test_practice_streams.py` (s90a, new file,
A only) gates: 32/33, `test_default_path_unchanged` [A-PRISTINE] fails in the combined tree. Every
other run in A passed, and A and B agree on all 8 existing suites (all PASS in both).

The cause is the gate itself, not the practice library. The gate requires that every tracked file
outside s90a's own landing list match f66b534 (`tests/test_practice_streams.py:842-865`, check at
`:861`). In the combined tree the six tracked files from s90b, s90c and s90d differ from f66b534, so
the gate names them:

```
FAIL test_default_path_unchanged: AssertionError: [A-PRISTINE] tracked files differ from f66b534:
['chapter_13_acceptance.py', 'modules/learning_telemetry.py', 'selfplay_orchestrator.py',
 'window_optimizer.py', 'window_optimizer_bayesian.py', 'window_optimizer_integration_final.py']
32/33 gates pass, 3.1 s
```

(`/mnt/scratch/s90p/logs/A_new_practice_gates.log`, line 38, sha256
`3bb22edb46efb71073087bb4103219dfb4738d9ebb9e185783781be0a0e64094`.) After a landing commit the gate
compares that commit with its parent (`:852-856`), so it goes green again only if s90a lands in a
commit of its own. If all four land in one commit it stays red. Which way to resolve it (land s90a
separately, or widen the gate) is a decision for the lead; this pass changed nothing.

## Results (one run each, no repeats)

A = combined tree (copy of land-s90). B = fresh clone at f66b534. "-" = not run in B (the file does
not exist at f66b534).

| Suite (command) | A result | B result |
|---|---|---|
| NEW test_practice_streams.py (gates) | **FAIL 32/33** ([A-PRISTINE], above) | - |
| NEW test_practice_streams.py --mutants --workers 10 | PASS, 58/58 killed | - |
| NEW test_selfplay_trend_record.py (gates) | PASS, 5/5 (T01-T05) | - |
| NEW test_selfplay_trend_record.py --mutants | PASS, 19/19 killed | - |
| NEW test_c13_lineage_ll13.py (gates) | PASS, 5/5 (L1-L5) | - |
| NEW test_c13_lineage_ll13.py --mutants | PASS, 33/33 killed | - |
| NEW test_step1_random_screen.py | PASS, gates 15/15, mutants 26/26, sentinel PASS | - |
| test_selfplay_nn.py all --parallel 8 | PASS, 46/46 gates, 59/59 mutants killed | PASS, 46/46, 59/59 |
| test_hash_fields_b7_b9_b10_b11.py --out data/cd17_hash_out | PASS, 7/7 gates, 41/41 killed | PASS, 7/7, 41/41 |
| test_step1_screen.py | PASS, gates 16/16, mutants 15/15, sentinel PASS | PASS, 16/16, 15/15 |
| test_window_anchor_brief2.py | PASS, gates 18/18, mutants 12/12, sentinel PASS | PASS, 18/18, 12/12 |
| test_s172_d6_2_checkpoint_reconciliation.py | PASS, 31/31 (377 assertions, 25 killed) | PASS, 31/31 |
| test_step0_switches_item6c.py | PASS, 16/16, sentinel PASS | PASS, 16/16 |
| test_miner_skip_switch.py | PASS, 32/32 gates, 48/48 killed | PASS, 32/32, 48/48 |
| test_step1_bayes_storage_path.py | PASS, P1-P3 and mutants, sentinel PASS | PASS |

Counts match each report's fix-pass figures (s90a 33 gates / 58 mutants, s90b 5/5 and 19/19, s90c 5/5
and 33/33, s90d 15/15 and 26/26; existing suites as in the s90b and s90d fix-pass tables). The
practice gate's 33rd check is the only difference.

## How it was run

- Landing folder: `/home/michael/tfm_worktrees/land-s90` (a link to `/mnt/scratch/tfm_worktrees/land-s90`),
  `git clone` of `/home/michael/distributed_prng_analysis`, detached at
  `f66b5347b6f5dd9fe45c1a1e1db8619842265615`. For each build: `git -C BUILD diff HEAD | git apply`
  (s90a has an empty diff; s90b, s90c, s90d passed `git apply --check` and applied clean), then the
  untracked files on its landing list were copied and checked with `cmp`. No file is touched by two
  builds. The six modified files were checked with `cmp` against their build worktrees: identical.
- Phase A: `cp -a land-s90 /mnt/scratch/s90p/A` (sha256 of all 17 landing files in A equals land-s90).
  Phase B: `git clone /home/michael/distributed_prng_analysis /mnt/scratch/s90p/B`, detached at f66b534.
- One tree per run: s90d says its suites ran each in its own clone, and test_step1_screen and
  test_step1_random_screen both count new files in `<root>/optuna_studies/`, so no run shares a tree.
  Each lane is `git clone --shared` of A or B, detached at f66b534; A lanes get the 17 landing files
  copied from A. Setup checked for every lane: same HEAD, same `git status --short` and same
  `git diff HEAD` as its phase. 23 lanes under `/mnt/scratch/s90p/lanes/`.
- Lanes ran with `xargs -P 10` (22 cores). Each suite started through a launcher that sets SIGINT to
  default before `exec`, as the s90b SIGINT note requires for test_selfplay_nn; every log records the
  child's `SigIgn` = `0000000001001000` (SIGPIPE and SIGXFSZ ignored, SIGINT not), and the six
  G-SIGINT gates passed in both A and B.
- Commands are the reports' own (s90a: `python3 -u tests/test_practice_streams.py` and `--mutants`
  with 10 workers as stated; s90b: `CUDA_VISIBLE_DEVICES= python3 -B tests/test_selfplay_trend_record.py`
  then `--mutants`, `tests/test_hash_fields_b7_b9_b10_b11.py --out data/cd17_hash_out`,
  `tests/test_selfplay_nn.py all --parallel 8`; s90c: `python3 -u tests/test_c13_lineage_ll13.py` then
  `--mutants`). The s90d report names its suites but no command line, so each suite's own "Run:" line
  in its docstring was used. For test_step1_screen and test_step1_random_screen I dropped the
  docstring's `taskset -c 4,5 nice -n 15` / `taskset -c 6,7 nice -n 15` prefix so the lanes are not
  pinned to the same two cores; it changes scheduling only.
- test_s172_d6_2: an empty `optuna_studies/` was made in both its A and B lanes before the run, as the
  s90d report did (without it, the suite fails 2 checks at f66b534 too).
- Python: `/home/michael/venvs/torch/bin/python3` (3.10.12), on this box.
- Afterwards: the four build worktrees show the same `git status --short` as before, the main repo
  is clean at f66b534, and no file in `/home/michael/distributed_prng_analysis/optuna_studies/` is newer
  than the lane setup.

## Combined landing list (17 files) with sha256

```
$ git -C land-s90 status --short
 M chapter_13_acceptance.py
 M modules/learning_telemetry.py
 M selfplay_orchestrator.py
 M window_optimizer.py
 M window_optimizer_bayesian.py
 M window_optimizer_integration_final.py
?? docs/drafts/item6_v1/READY_S90B_CD17_TREND_20261204.md
?? docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md
?? docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md
?? docs/drafts/item6_v1/READY_s90c-ll13-lineage_20261204.md
?? docs/drafts/masking_v1/
?? scripts/practice/
?? tests/test_c13_lineage_ll13.py
?? tests/test_practice_streams.py
?? tests/test_selfplay_trend_record.py
?? tests/test_step1_random_screen.py
?? utils/step1_sampler.py

$ git -C land-s90 diff --stat
 chapter_13_acceptance.py              | 222 +++++++++++++++++++++++++++++++---
 modules/learning_telemetry.py         |  50 +++++++-
 selfplay_orchestrator.py              |  21 +++-
 window_optimizer.py                   |  64 ++++++++++
 window_optimizer_bayesian.py          |   4 +
 window_optimizer_integration_final.py |  31 +++++
 6 files changed, 367 insertions(+), 25 deletions(-)
```

(This PROOF file is new and untracked too; it is not on the landing list below.)

| Build | File | sha256 |
|---|---|---|
| s90c | chapter_13_acceptance.py | 22e1d889df4c844a36a8a514579c135389aab5d66753ad4ddb9991ce6ccf587e |
| s90b | modules/learning_telemetry.py | 1aa964405833741d7e93aec99d152ce94e9962b950abc31a17f6151a63af74e6 |
| s90b | selfplay_orchestrator.py | cdccbb75e0396690bbf3bc94dfd88a0a00f37946d1e9c1d9cc98212213a98189 |
| s90d | window_optimizer.py | b86cdfcc069ecaf1429fe873ee0d46c3a25da7f260bf92b7bd5897873a214686 |
| s90d | window_optimizer_bayesian.py | 3333e8bad7b2ad7500924c58685ba27a4d2f29ee2ef9dad8d5f105875f2e4ac7 |
| s90d | window_optimizer_integration_final.py | a4f26c2aaecab25c9d128d0872f92e545467beb8d1f833aa8c1e0c017c50f668 |
| s90b | docs/drafts/item6_v1/READY_S90B_CD17_TREND_20261204.md | 707b721d91208250c286cdd58de2d2a44f0b92226e7c0d03047a7f005a508f40 |
| s90d | docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md | be3a1b248f64cd060c3f8ca6b0640a2a0bebede89d89f8ce8d0df1ea871a7443 |
| s90a | docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md | ce919695363fa0507d7ce8a651954dfc74d74e8e5b3bffc2cb2dca1264145fa0 |
| s90c | docs/drafts/item6_v1/READY_s90c-ll13-lineage_20261204.md | f05a52d19ab03d2d8c0406d563484028c333c0dac52d9f3170d4fd08511df951 |
| s90a | docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md | 8d4ec0aae9aa20796552d01692d7042e8ced9aa6b38b3c141fc1d9f65249d214 |
| s90a | scripts/practice/practice_streams.py | 873df1601662d9f28af6ca47bd52d81c08440e6b7b9c16bb6d47c252dc98cd08 |
| s90c | tests/test_c13_lineage_ll13.py | a65e8c698e4324fddef3da3807ab53c6632a8c1b8c39970db6cd297474fb0ba7 |
| s90a | tests/test_practice_streams.py | b735ac5414ac69c44224dc05ad9cc7350587ae2fe5b4f1939d0427d8698d0e48 |
| s90b | tests/test_selfplay_trend_record.py | ca8505e2df7d4aa154ae362b8a2c4224afedca6a28fa6dc9e33ca7df11b6e4dc |
| s90d | tests/test_step1_random_screen.py | bf6e8c57ace903839b72d009a8969d8b1a5fa3544b8dfc04b4a98508602a3eb1 |
| s90d | utils/step1_sampler.py | 0b92e79e344daff44b5c511124d306e25af65c9b646ecf85e75049974612522c |

These hashes agree with the ones the reports quote: practice_streams.py 873df160..., its test
b735ac54..., chapter_13_acceptance.py 22e1d889...587e, test_c13_lineage_ll13.py a65e8c69...0ba7,
window_optimizer_integration_final.py a4f26c2aaecab25c (the s90d miner log header).

Not landed: s90a `data/`; s90d `docs/drafts/item6_v1/s90d_logs/` (the s90d list calls it "Evidence
(optional to land)", and the task excludes logs unless named; it is listed as optional, so I left it
out). The s90d report cites hashes of files in that folder, which stay in the s90d worktree.

## Where the logs are

`/mnt/scratch/s90p/logs/` (one log per run, named `<A|B>_<suite>.log`; header lines `S90P LANE`,
`S90P CMD`, `S90P HEAD`, `S90P CHILD SigIgn`, `S90P END ... rc=`). Scripts in `/mnt/scratch/s90p/scripts/`.
All hashed in `/mnt/scratch/s90p/logs/SHA256SUMS`:

```
4162b598baca8e48829071116844964231550e06b68f4d0a5d913a525a522db2  logs/A_hash_b7_b9_b10_b11.log
59e82de6b908c08ece11d1415c3608381a7ee67e2e73b8209581da8ff45aca83  logs/A_miner_skip_switch.log
521e378d566c1d4c3d691c447bfeade5c4187d3d6e2b7b157817a3b6eea098d8  logs/A_new_c13_lineage_gates.log
57399d20cc6d84798a7a0f2eefc5cd8262d3bf8997fb65f546bd7c5a6c121c92  logs/A_new_c13_lineage_mutants.log
3bb22edb46efb71073087bb4103219dfb4738d9ebb9e185783781be0a0e64094  logs/A_new_practice_gates.log
46464d0f79b4a42a74af9f897b9507d9920fa07a94cf1342013b2ad7e21d2849  logs/A_new_practice_mutants.log
fa3d694286a74affef8c661ae412ade57fd6fb018313e987e0515a8507cf287d  logs/A_new_step1_random_screen.log
ae9d4bf1b65331ad029c939c4bed7f2db27386ebd68d84b959986d1eea2a93de  logs/A_new_trend_record_gates.log
817c5cf11c0d13d6b05936d9248488739dabf2359d544d5abbee3161a4bc2dee  logs/A_new_trend_record_mutants.log
13f69cdbc826cd16ad5bab996aded3aaaf6138887bcdfe903043810a32cba19a  logs/A_s172_d6_2.log
206938cd8876bc0f7e02a3c1e377ddfcbe12460330e03f03c23f0406a1904c13  logs/A_selfplay_nn.log
0082e3073ff11aae12c24c9a6977bf36893517b449e82ce47aaec4c0deefd119  logs/A_step0_switches_item6c.log
2ddb0dd955a876f9377e1f4414783b4eee831c0620a6f09c7e9ca987f3f1bc86  logs/A_step1_bayes_storage_path.log
667bb71a2e413ecacde152eb375b63e670e644a3663420031347c808d4baef10  logs/A_step1_screen.log
84660ac6dc6e948bdb4dad5b1b5611eda9b65ca80133791078a8b8e442e0fe41  logs/A_window_anchor_brief2.log
03221051c1911773cc0ee9eb57c53ebcc4e14a5e5c75192d1cde4eb803174dd8  logs/B_hash_b7_b9_b10_b11.log
c4599875a96ddf9532b617619ab8ff72a374cc18a60fe41ea42bb47f42a5fcc0  logs/B_miner_skip_switch.log
6eb3eaedb44b25470641854bb5dfc113305cad74e3bcc0af820413916378770e  logs/B_s172_d6_2.log
8aa892fa0c85a29fdb4fc8bea88c1a5b150985683b063dcdf37dcd89b34fea7b  logs/B_selfplay_nn.log
e49708693559d7ffb5ecc92b27287155005d0e10ccf77f6e1c5131ec1001832f  logs/B_step0_switches_item6c.log
f44b51230d305074a833e5055d8c819c12e3b8e1e0aad605ed0d85190278e7d7  logs/B_step1_bayes_storage_path.log
cc2f1e8792c895fcc1c2a9fba195b2c4ee15e425e2724bce94189fa07467de30  logs/B_step1_screen.log
f5a15ef490f4f13fe7786037eaec3d4ab16c67d12dd6fba37b6bc8a76784aa94  logs/B_window_anchor_brief2.log
3d85e48bc1c24efbffe228b686089c5fd807fefd71e46b3b72be8c18ce80f1bb  logs/_xargs_summary.txt
```

Suite output folders stay inside each lane tree (for example
`lanes/A_selfplay_nn/data/selfplay_nn_v2_tests/run_20261203_225720/`). Nothing was deleted.

## What stopped me

Nothing stopped the build or the runs: all patches applied clean, no shared files, every run finished
once (all rc 0 except A_new_practice_gates, rc 1). The one open item is the [A-PRISTINE] failure above,
which blocks a single combined landing commit until the lead decides how to handle it.
