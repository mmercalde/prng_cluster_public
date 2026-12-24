# B119: landing by the owner's hand

Set made for: b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5 plus B35's package r3. **B35 lands first.**

**Refitted by the finisher, 2026-12-24, on c33d31de599f6ab838d9b12d53ac7cec4fb5bb98.** 22 files: the 21 below and `tests/test_b35_step2_pin_default.py` (the ruled test edit). The owner runs one helper that does sections 1 to 3 up to `git add`, then his own `git commit` and the two pushes. No code or test byte changed.

Only Michael runs these lines, on VM101, after the proof has passed. No agent ran any of them.

Form: `docs/drafts/loop_v1/registry_repair_land_20261125/OWNER_LAND_STEPS_PART2.txt`. The whole set is one hand commit: `scripts/owner_land.py:86-87` refuses
`agents/watcher_agent.py` and `agent_manifests/`, and the other files must not land apart from them.

## For the lead, before the owner starts

1. **Fill in `B=` below with the full sha of B35's landing commit.** Against `b6f5e60` the check would list B35's own changes.
2. Remake `todo_edit.diff` on that commit. B35 (and B179, if it lands first) edit the same top lines of the to-do file. Then renew its hash in the table below, in
   `landing_sha256.txt` and in `run_b119_proof.sh`, then `RUNNER_SHA` in `kr_b119_proof.sh`, then `SHA256SUMS`.
3. If the owner says yes to `proposal_b35_manifest_test.diff`, apply it in the landing tree and add `tests/test_b35_step2_pin_default.py` to `landing_paths.txt`, to
   `landing_sha256.txt` (`7fb583abcca223769e7416d1b909edadef5ad33d8476daf8fe6a78caa796c039`), and to the `git diff` and `git add` lines.
4. Put the landing tree on VM101 at `/home/michael/tfm_worktrees/b119-land-r1-20261223`: B35's landing commit, the four diffs, and this folder. With another name, change `W=`.
5. Add `PROOF_RECORD.md` to this folder, to `landing_paths.txt` and to the `git add` line, and renew `SHA256SUMS`.
6. **No WATCHER run may be going while the files are copied.**

## 1. Nothing may have changed

```
cd /home/michael/distributed_prng_analysis
W=/home/michael/tfm_worktrees/b119-land-r1-20261223
D=docs/drafts/b119_landing_set_20261223
B=c33d31de599f6ab838d9b12d53ac7cec4fb5bb98
git status --porcelain
git diff --stat $B HEAD -- agents/registry/parameter_registry.py agents/watcher_agent.py agents/watcher_applied_record.py agents/watcher_applied_types.py meta_prediction_optimizer_anti_overfit.py tests/test_b119_attack_s548a.py tests/test_b119_compare_k_folds.py tests/test_ch14_diag_land_defaults.py tests/test_flag_model_binding.py tests/test_r19_score_carryover.py tests/test_s453a_b119_attack.py tests/test_s463a_b119_attack.py tests/test_s468a_b119_attack.py tests/test_s477a_b119_attack.py tests/test_s484a_b119_attack.py tests/test_step5_old_vmap_guard.py tests/test_watcher_applied_record.py tests/test_why_report_flags.py agent_manifests/reinforcement.json tests/test_attack_s467a_b143_b144.py docs/TODO_CONSOLIDATED.md
sha256sum agents/watcher_agent.py
```

Both git lines must print nothing. The last line must print `fa4e92573137b0e2174efe738562457cca27b9a2e9f2bc1a245dfdd52e2edcbf` (B35's file). Anything else: stop and tell the lead.

## 2. Copy and check

```
mkdir -p $D
for f in $(cat $W/$D/landing_paths.txt); do cp -p $W/$f $f; done
sha256sum -c $D/landing_sha256.txt
(cd $D && sha256sum -c SHA256SUMS)
```

Every line must end in `OK`. The 21 files after the copy:

| File | | Landing | sha256 |
|---|---|---|---|
| `agents/registry/parameter_registry.py` | changed | in the same commit | `18005fd1d37ac5148154229c543365b67fceef4d4c622bd318a5061043430bb1` |
| `agents/watcher_agent.py` | changed | **by hand only** | `27bb23b735a632c9d742d3fa861cc713255cf15c2fed2d27d20cfee86b3089a9` |
| `agents/watcher_applied_record.py` | changed | in the same commit | `132f376d82622e9a780000c2f1632b2bcfa1d5d0858d56c4200707696858e82c` |
| `agents/watcher_applied_types.py` | changed | in the same commit | `9913874fea87c5e03590d03fe8a072b0d81114d20934310ea6d289320f91424c` |
| `meta_prediction_optimizer_anti_overfit.py` | changed | in the same commit | `781be2e57aa598c77865a4df79bae0337adfe56e215bb44d318eac19b64c2bfd` |
| `tests/test_b119_attack_s548a.py` | new | in the same commit | `95c7f0fe754bd1917c5da9d5a22bd4ca7de5fb2342de299ab90d0df58f4557ff` |
| `tests/test_b119_compare_k_folds.py` | new | in the same commit | `fba4116194371ac10b337cef77ae15aa42fd481441aff3c86a6af9b325bfaa00` |
| `tests/test_ch14_diag_land_defaults.py` | changed | in the same commit | `283092b2d282c361f8db0ff190ea684ed1bbd6e38b9306e296c1f819e9c1bec0` |
| `tests/test_flag_model_binding.py` | changed | in the same commit | `1b2af46fdcb0a82f5992642ad2fd59cad4a8d8397758ab90fcd31375c380e4bf` |
| `tests/test_r19_score_carryover.py` | changed | in the same commit | `2e880e9e44cadcd019ca36006b2f5a1db01b79f5635d3d4220a11dd770b0db0c` |
| `tests/test_s453a_b119_attack.py` | new | in the same commit | `3a26df5ff31dd17fa94746e50a10b1084d7aa569b96e2c0cea6750bc74cc8559` |
| `tests/test_s463a_b119_attack.py` | new | in the same commit | `55aa719eb1c408308802902ef73ea86a60c3670025a6d25242819955adad9635` |
| `tests/test_s468a_b119_attack.py` | new | in the same commit | `84e6c74c3dd680e8d507f1baf1c8bec583b868ce9f07b99e8d587a0f43dde59e` |
| `tests/test_s477a_b119_attack.py` | new | in the same commit | `eb0f5de37d1b7fe85db5ac617a08b8faca292a70cf43c59eb4c1b4239bdf58ae` |
| `tests/test_s484a_b119_attack.py` | new | in the same commit | `1dcda015d216cf3d25b0bb58d8342770f89b10899866b7200e3fe0a1686d853f` |
| `tests/test_step5_old_vmap_guard.py` | changed | in the same commit | `e10e7ade3440b0fb462a84783097b7194c6c2b17e76bc3c441ce730b12f0d74b` |
| `tests/test_watcher_applied_record.py` | changed | in the same commit | `caa23fa9b65abd7cf67e61f9a8c1d7822e6d81607f0fd9ea349f78870120315c` |
| `tests/test_why_report_flags.py` | changed | in the same commit | `91532d61aa80d212bd60b32f882139973e9189f4fe99df854ebedb452053e803` |
| `agent_manifests/reinforcement.json` | changed | **by hand only** | `0b2df6fc7b3c59487f50bbd1f00c25e4dcfca889c7f430693c07ca5e3e5ba21a` |
| `tests/test_attack_s467a_b143_b144.py` | changed | in the same commit | `7030eda816695de4c9db5549469e8c890a3799ff858f693f9d1ad37509d09a7a` |
| `docs/TODO_CONSOLIDATED.md` | changed | in the same commit | `0ecaa54ac7fcc5203c931adac5b3ef72bc99ddf1431754c88301ffa26166a626` (changes with step 2 of the lead's list) |

The files of this folder are checked by its own `SHA256SUMS`, which cannot list itself.

## 3. Add and commit

```
git add agents/registry/parameter_registry.py agents/watcher_agent.py agents/watcher_applied_record.py agents/watcher_applied_types.py meta_prediction_optimizer_anti_overfit.py tests/test_b119_attack_s548a.py tests/test_b119_compare_k_folds.py tests/test_ch14_diag_land_defaults.py tests/test_flag_model_binding.py tests/test_r19_score_carryover.py tests/test_s453a_b119_attack.py tests/test_s463a_b119_attack.py tests/test_s468a_b119_attack.py tests/test_s477a_b119_attack.py tests/test_s484a_b119_attack.py tests/test_step5_old_vmap_guard.py tests/test_watcher_applied_record.py tests/test_why_report_flags.py agent_manifests/reinforcement.json tests/test_attack_s467a_b143_b144.py docs/TODO_CONSOLIDATED.md
git add $D/package_b119_land.diff $D/manifest_edit.diff $D/tests_only_s467a.diff $D/proposal_b35_manifest_test.diff $D/todo_edit.diff $D/todo_landing_check.txt $D/test_results.txt $D/PROOF_LIST_B119.md $D/run_b119_proof.sh $D/kr_b119_proof.sh $D/landing_paths.txt $D/landing_sha256.txt $D/HAND_LANDING.md $D/READY_b119_land.md $D/SHA256SUMS
git status
git commit -m "B119: Step 5 compare mode can pass its fold count to its children (switch apply_compare_k_folds, off by default), hand-landed (Claude attack s548a, check s560a, restage s693a; row B119; record docs/drafts/b119_landing_set_20261223)"
```

`git status` must show only the files above, all staged. `agent_manifests/reinforcement.json` matches `*.json` in `.gitignore`, but it is tracked, so no `-f` is needed.

## 4. Push, both remotes

```
git push origin main
git push public main
```

## After the landing (lead)

- Row B119 and the top "Brought current" line say "this commit". Put the landing hash there in the next commit, or `scripts/todo_landing_check.py` fails.
- If the landing is not on 2026-12-23, change the day in the "Brought current" line first. This changes the to-do file's hash.
- After the byte check, remove the proof and scratch folders named in the READY.
