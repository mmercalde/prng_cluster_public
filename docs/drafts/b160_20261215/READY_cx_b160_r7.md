## Prior record

### Searches run

```text
rg -n 'B160' docs/TODO_CONSOLIDATED.md
  Exit 0, three matching lines (5, 400, 401).
rg -n -l -i '\bB160\b|s397a' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/
  Exit 0, one matching file (docs/TODO_CONSOLIDATED.md).
cat attack_inputs/s397a/ATTACK_R6_s397a.md
  Exit 0, read in full.
git show e170f9b:tests/test_step1_b123_published_trial_config.py
  Exit 0, retrieved the two original test bodies.
sha256sum -c docs/drafts/b160_20261215/SHA256SUMS_cx_b160_r6
  Exit 0, both round 6 artifacts verified.
```

- **ALREADY RECORDED** — B160 is row 400 in `docs/TODO_CONSOLIDATED.md`. Round 6's selection and test changes are in `docs/drafts/b160_20261215/READY_cx_b160_r6.md:10–11,29–32`. s397a recorded items 1–6 as held with a CLEAN result and recorded O1–O4 in `attack_inputs/s397a/ATTACK_R6_s397a.md:33–148`. The attack cites the owner's 2026-12-15 20:44 and 20:53 rulings at line 17. The round 7 brief supplies the owner's 2026-12-16 10:51 disposition of O1–O4.
- **NEW** — The round 7 regression, mutation and package verification results below implement the O2 ruling. The searches covered this clone. The host outside the clone, SER8 archives, the private repository and other project files were outside the search.

## READY

### O2 regression tests

Both test bodies match `e170f9b` and use the default legacy-checkpoint fixture at `tests/test_step1_b123_published_trial_config.py:96,148–154`. Removing the two new functions from the round 7 test file reproduced the round 6 file byte-for-byte (exit 0). The existing refusal tests are at lines 958 and 1479.

| New test | Assertions restored |
| --- | --- |
| `test_order_inside_a_generation_comes_from_the_rows_on_a_legacy_checkpoint`, `tests/test_step1_b123_published_trial_config.py:965` | The rehashed trial number is 41. Row order is preserved after the rehash and when both settings become unavailable (lines 974–984). |
| `test_f2_the_study_digest_is_kept_on_a_legacy_checkpoint`, `tests/test_step1_b123_published_trial_config.py:1486` | The per-trial study digest matches both the snapshot digest and the file digest. `lookup_study_files_sha256` includes every study and is `None` on a fresh run (lines 1499–1508). |

### Acceptance runs

Runs used the project Python with GPU devices hidden and pytest plugin autoload disabled. Logs and exit-code files are under `/tmp/cx-b160-round7.YTzbvF/`.

| Command | Result |
| --- | --- |
| `python3 -m pytest -q -p no:cacheprovider tests/test_step1_b123_published_trial_config.py` | Exit 0, 530 passed, 0 failed (528 + 2 unparametrized cases, `published.log`). |
| `python3 /tmp/cx-b160-round7.YTzbvF/run_lanes.py` (collected and ran each published-trial node once in 14 pytest lanes) | Exit 0 in every lane, 530 passed, 0 failed (528 + 2 unparametrized cases, `lanes/`). |
| `python3 -m pytest -q -p no:cacheprovider tests/attack_s397a/` | Exit 0, 24 passed, 0 failed (`attack.log`). |
| `python3 -m pytest -q -p no:cacheprovider tests/test_b160_step1_run_identity.py tests/attack_s386a tests/attack_s388a tests/attack_s390a tests/attack_s393a` | Exit 0, 48 passed, 0 failed (`identity.log`). |
| `git diff e170f9b --stat -- . ':(exclude)tests/**'` on reconstructed round 6 and round 7 work trees | Both exit 0. The stats match, with 6 tracked non-test paths, 280 insertions and 108 deletions. Including the new-file copies, all 11 non-test patch sections and their stats match round 6 byte-for-byte (`package.log`). |

### Mutation runs

For each row, `python3 -m pytest -q -p no:cacheprovider --tb=short tests/test_step1_b123_published_trial_config.py::<test>` ran the corresponding legacy test by node ID, first mutated and then restored. Both mutations ran under `/tmp/cx-b160-round7.YTzbvF/mutant/`. After both restorations, `cmp` returned 0 against the clone's production file.

| Test | Mutation | Mutant | Restored |
| --- | --- | --- | --- |
| Order, line 965 | Sort entries with unavailable trial numbers by ascending row ordinal in `window_optimizer_bayesian.py:1475`. | Exit 1, 1 failed at line 983. It returned `[(12, None), (39, None)]` (`order-mutant.log`). | Exit 0, 1 passed (`order-restored.log`). |
| Digest, line 1486 | Write an empty mapping for an unused lookup in `window_optimizer_bayesian.py:1247`. | Exit 1, 1 failed at line 1508 with `{} is None` (`digest-mutant.log`). | Exit 0, 1 passed (`digest-restored.log`). |

### Owner disposition and limits

- O1 accepted by the owner (2026-12-16 10:51). This is the label-ambiguity expectation for `test_one_checkpoint_id_used_by_two_runs_is_not_guessed_at` recorded in `attack_inputs/s397a/ATTACK_R6_s397a.md:96–100`.
- O3: A pre-B160 checkpoint folder named exactly like a label takes precedence over that label's unfinished `<label>--step1_*` checkpoint (`_select_checkpoint_run_id`). In production the resume then fails closed on the context digest (`utils/checkpoint_d6_2.py:545`). No test exercises it. VM101, 2026-12-16: 25 pre-B160 folders, none named like a configured label.
- O4: tested by SIGKILL only; power loss mid-write stays in scope (owner 2026-12-14 17:13), covered by reading.

### Package and SHA-256

`package_cx_b160_r7.diff` is the full tracked diff against `e170f9b` for the landing package, with the clone-only `AGENTS.md` excluded as in round 6. Twelve files absent from `e170f9b` ship at their repository-relative paths under `r7_new_files/`. Ten came from round 6, and the two s397a copies match the supplied files. The package check applied the diff and copied those files into an export of `e170f9b`. It exited 0 and verified all 25 payload hashes against the working tree (`package.log`). The existing attack inputs and round 6 artifacts remain local to the clone.

New files in the cumulative package, under `r7_new_files/`:

```text
7e7898463087cecfd7a92b258b0b0234d6bd6e0f6f17c021b4e0a67006c40c5d  docs/drafts/b160_20261215/READY_cx_b160_r2.md
f1d0fcdd03951047a280c57fb37b633272f3250648a80227f38748f3599363ca  docs/drafts/b160_20261215/READY_cx_b160_r3.md
6ea774cd634d2218ff2528a73eecd854b7fef8afea7f27b64c2e7537b78c7759  docs/drafts/b160_20261215/READY_cx_b160_r4.md
8da9485ed9cb0e5e23e368c9b248d7906d38a62b8d3ae572f9ecb4d0f343ecc3  docs/drafts/b160_20261215/READY_cx_b160_r5.md
3b47159617f624ed2b3e27c5cd397c912936b16e56a7fd678c4586f429c65682  tests/attack_s386a/test_attack_s386a_b160.py
8077aa13296f0f9ff2c608a666f0410363d68d81e085160569a55ee9157ffacc  tests/attack_s388a/test_attack_s388a_b160.py
62c7325410dacc8354a318d80f0f5ed984c565b10cf6f5354f9b9fd9dbbada86  tests/attack_s390a/test_attack_s390a_b160.py
290d567c446df05d000c4e60cb595228c2f717cb8690cb894ecb97a24cab682f  tests/attack_s393a/test_attack_s393a_merge.py
9d135ef8094ca83f7388d58c7165f52121644ccbae49f3130af6b8db40e848b7  tests/attack_s397a/test_s397a_attack.py
a8ca69221fba71a14cd1972a1fd571cf005bb4878d6129367b3952a204b1a80f  tests/attack_s397a/test_s397a_legacy_bodies.py
cc348f0ec3f99694b84ccc57459963844febcbf8df747687f65e444a43d0c348  tests/test_b160_step1_run_identity.py
6baa9bdbff342ab02f43b0538b5baa064d7c3c7fdbab7580de7c35b128bb4f89  utils/step1_run_identity.py
```

Tracked files changed against `e170f9b`:

```text
01c6d02f183d0098927169d4323e13c6467c4cd0eba423105cfa7f6280b26d9e  chapter_13_orchestrator.py
ffc6384930cc4db2abb2ab4973a229c3ecc65bed4ade096f50dca5832ce391e5  database_system.py
ae42e5a5a2e4e267fe34729d7ef34b1c9b26b1bb17d96f83737f6c77dabb7c71  tests/attack_s332a/test_s332a_attack.py
f58ac74b7d131d9e3be2635398272afcd2d31d8e00945562d5c8ad666ee41fc2  tests/test_step1_b123_published_trial_config.py
da6080be4a0714130b508eaa9d5b399d107b6f698d44fe3f9f87439b9bf04cba  tests/test_step1_b123_s363a_round.py
366ee01044c6334a8b3da5cf8471747c87f1bacb795aaa88ae3aaf199864a35e  tests/test_step1_b123_s370a_round.py
e3e3968001dcdecf9ab92373b98df6d91a92ab0175d789baa57cb092d2ae55fa  tests/test_step1_b123_s375a_round.py
03a9493fc0ab40809c0c4485b12b66bc2410cb146c8fc59932f4455767187bbc  tests/test_step1_b123_s379a_round.py
e7ea72966cdfab86ef5b679f10c8fe5cef28208e252fd3ac07b504e567d22ebb  tests/test_step1_random_screen.py
fa97a9bbf4f7444590111ce7c592476a2fa47cdaeb890290a3a534013f0a4ded  utils/checkpoint_d6_2.py
8d66476b0052d8464c9c375d0235fd0af38dc3767398cc0ae36db5a1da01d6bd  window_optimizer.py
ee5b57a826938e80117a1e514cb191f97ec2198cc36ca4ae2627539e4cd219dc  window_optimizer_bayesian.py
706abb151fdcf57a05482cf5fc3292482b6f7320a7f4852d4b57b3a28155d9f6  window_optimizer_integration_final.py
```

`SHA256SUMS_cx_b160_r7` lists the hashes of the diff, this report and every file shipped under `r7_new_files/`.
