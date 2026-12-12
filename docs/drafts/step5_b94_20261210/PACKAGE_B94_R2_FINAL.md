# B94 round 2: the final package (s235a, 2026-12-10)

The tree Team Beta reads in round 2: main `513224aeb29dd3936c10abd8e39a3c3ba4c0c27f` plus the files below. Not committed. Beta's round 2 review, the lead's proof and the owner's yes to land are still to come. Nothing here measures pool hit rate.

## Prior record

**Searches run:** listed in the reply, `docs/exchange/to_beta/X-B94-COMPARE_R2_ALPHA_REPLY_step5_failed_family_package.md`, "Prior record". The same documents decide this file.

**Labels:** everything here is ALREADY RECORDED in that reply or in the reports it cites. Nothing CHANGES A RULING.

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository.

## The three fixes

1. **Rollback of a failed child** (Beta round 1, Q4; `meta_prediction_optimizer_anti_overfit.py:478-491`).
2. The failed child's sidecar is checked against its archived copy and removed before any model file is put back.
3. If that stops half way, no sidecar is left beside a wrong or partial model.
4. **The failure record** (Beta round 1, Q6; `:171-200`, `:415-418`, `:478`, `:507`, `:550`).
5. The compare summary is written as each child exits, and again before files are put back.
6. A stopped run's summary says `incomplete`, and `restore_error` names the error and the folder with the good copies.
7. **The winner copy** (found by Alpha; `:553-562`).
8. The last child's sidecar is removed first, the model files follow, and the winner's sidecar comes last.
9. This clear does not refuse when the sidecar differs from its archived copy; the attack judged that right.
10. A run without a fault gives the same files as round 1, except in three rare cases listed in the reply.

## Open items

The reply explains each one.

1. A failed file-existence check can delete the baseline model: 38 of 59,944 cases, the same 38 in round 1.
2. A stop just after a child fails leaves that child's own matching pair in place.
3. An error while archiving is not named in the summary.
4. One failed look-up or read can end a run normally with other files: 195 cases, 194 in round 1.
5. N2: a silent wrong copy is not noticed.
6. N3: the put-back writes through a link a child left.
7. Round 1 Q8 (A3): a non-finite family can win if it is the only one that succeeded. Deferred.
8. The last lines of each child's error output: a separate change after this package lands (owner, 10:50).
9. Step 5's non-zero exit when every family fails: needed before WATCHER's loop-back switch (B109, B129).
10. `training_health_check.py --regrade` counts a stopped run as a compare run. One line, outside this package.
11. Seven test gaps. The covering cases are in `test_s231a_attack3.py`, not in `tests/`.
12. A5, A6, A7, A9, A10, P1 and P2 from the first two attacks.

**Before landing:** the full fresh-copy proof, with the long `tests/test_ch14_diag_land_defaults.py` run on this tree.

## Files

**Code and tests**

| File | sha256 |
|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | `8238f3be92403df6a21fa4308d9831ea377f4611a109ce2fe2020fd286707954` |
| `tests/test_ch14_diag_land_defaults.py` | `30c0e5e6639f32f6e083733529d0dd5ccc567f6cb61351c16f5c081f28b24f19` |
| `tests/test_flag_model_binding.py` | `b536ac0ce990d64385b7482f862e17fa37a9d653ff9ee7e0626a708d0d295c78` |
| `tests/test_r19_score_carryover.py` | `ffcd82e668e4e54cf125bbb951c9841c5e8883962230742e6a4f48c7d271bfe7` |
| `tests/test_step5_old_vmap_guard.py` | `b3dfc44753d97bf082661d8e618090a192bbd9e7a22029e180ee3e8e95270df4` |
| `tests/test_b94_compare_failure_paths.py` | `eb279bee4988fae450c71cf40bf9392f9e32a530a412516b0042b8dde035b7f6` |
| `tests/test_b94_pair_restore.py` | `375e2b316ef17750e4063304f4875a57d7080a40cfeefc4b2adc4a601c3276cb` |

**Exchange**

| File | sha256 |
|---|---|
| `docs/exchange/to_beta/X-B94-COMPARE_R2_ALPHA_REPLY_step5_failed_family_package.md` | `f6abced10f8ac44e40ebe27645567d95ee9793481b1176c37c753e2d6baff855` |

**Records,** in `docs/drafts/step5_b94_20261210/`

| File | sha256 |
|---|---|
| `ATTACK2_s183a.md` | `ea5d5150780ac25f051a8b2fe0bc60ba16b78671a6920418529703055e5ac2bd` |
| `ATTACK3_s231a.md` | `328c9662e60495f0dbe3964b0ca690f736d916c30c3cb79ddd72bd5d0f24f9e7` |
| `ATTACK_s180a.md` | `639cdd5dbe8edf1206db379ea14b081f78b18b337cf04a49b1eb1ca7c70fa047` |
| `PACKAGE_s187a.md` | `7fd7ff7a52df907d0b921ee9ba50d238fa77c1b1e8ab442df415607dcf3e7312` |
| `READY_s181a.md` | `3a5737ac8ebd78492ceb66bf0c798354b311ffc3dae874125b0eacb1d990dc46` |
| `READY_s206a.md` | `2898ee503397a5f5eef54b04b8ba8a0e90e352407e8b8bcdebe958b4d7a0d888` |
| `READY_s214a.md` | `58712ce90daa15404fbb683999e81ba83964137b10af92393ba3c4b2cea097b8` |
| `SHA256SUMS_s206a` | `0a81f5ec27debc7949b594a2addad8f0e795925ddfacaec8ce5a3c9b9457f6f4` |
| `SHA256SUMS_s214a` | `f0ee0c2b3a0e34f0092b304b9a05bb62b8113e9ed6497242c04c70ea464aad75` |
| `SHA256SUMS_s231a` | `4f65e6d90ad072863579397074603ef1d6fff4f1363ca128b19136124a0aea98` |
| `attack3_compare_off_s231a.py` | `17355e0bf3df2af273642fbf584d67c48a54e39544ae5e7cb8d83808b7684e30` |
| `attack3_fault_harness_s231a.py` | `7b376374aca06fb76f57bf378830eccf80bdadc5d4a95907d7daaedbfa92f730` |
| `attack3_nn_seeded_s231a.py` | `7f2660c38de811c59711350b2034fbcb89584d0c2cfe12d64ee8012d07dd753b` |
| `attack3_normal_runs_s231a.py` | `bbb3e5b765aa8a8bbfe4f13fdfed4840169ea083c9355da373fc515633d42bcf` |
| `fix_s181a.diff` | `e227fc6f79d0ebaedf42e53d0d4633656e98020b0870a1e57a996c1a43056664` |
| `mutate_s181a.py` | `682d7c6f24fa78b157f96efcf33d3b3cabdf4addcb6f283382350c53211699d6` |
| `mutate_s187a.py` | `42fe4090bcb24f4beadbc522820685d2bd5fc4f52b37924c0b766c93b385cdaf` |
| `mutate_s206a.py` | `ddea4a83ab66d41168e42d45ce02d88410e49cd5c0093126b2804d2a2af2cdea` |
| `mutate_s214a.py` | `529fae2d8d8efa0e777278ebb3a39de40a6359d091e2c4a1f7c3526f6c080d95` |
| `mutate_s231a.py` | `5cf86869db15258a7ed176f8c2b8ad0583bd90da22cfad3c5ed0983aff2b2e85` |
| `package_s206a.diff` | `f974b07b03f2b4b5e431f27c0128742c1caa20ac1eb64bf9112d1abae2146e73` |
| `package_s214a.diff` | `8d3611911ea3f27d87fc1c11d1af3f27f4dc6644ac82dccd4a6d0fc3cb693510` |
| `probe_winner_s206a.py` | `39620701176c3dfb506d289bd2d985876fff9eb14d818882b881575d84af4d83` |
| `proposed_land_defaults_s187a.diff` | `7b925340b47f757c5d3c761de4b8488e15f0be173569a2f23c2c3da28a0992c8` |
| `test_s231a_attack3.py` | `63da4fb5a7df89a1258a9b3378d2f3c6e2efca46c936de5379d11bb7fdedfcf0` |

- **Not listed:** this file and `READY_s235a.md`.
- **Superseded, kept as history:** `package_s206a.diff` and `SHA256SUMS_s206a` (replaced by the s214a pair), and `PACKAGE_s187a.md` (round 1).
- **`SHA256SUMS_s231a`** uses names relative to this folder for the first seven entries, and relative to the s231a work folder for its logs.
