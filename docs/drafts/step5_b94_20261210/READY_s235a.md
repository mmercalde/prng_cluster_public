# s235a: B94 round 2, tree and reply ready to stage, 2026-12-10

The round 2 tree is built in this worktree and the reply to Team Beta is written. Both are ready to stage and send.

- **Worktree:** `/home/michael/.local/state/api-agents/worktrees/20261210-222855-s235a`, at main `513224aeb29dd3936c10abd8e39a3c3ba4c0c27f`
- **Reply:** `docs/exchange/to_beta/X-B94-COMPARE_R2_ALPHA_REPLY_step5_failed_family_package.md`, sha256 `f6abced10f8ac44e40ebe27645567d95ee9793481b1176c37c753e2d6baff855`
- **Package list:** `docs/drafts/step5_b94_20261210/PACKAGE_B94_R2_FINAL.md`, sha256 `ac96cf9e81756f64d4796229c43fa57da597878d9c25b543979b78786c7e8190`

I ran no test suite, GPU, rig or relay, and I committed and pushed nothing. I changed no code beyond applying the package. Nothing here measures pool hit rate.

## Prior record

**Searches run, deciding documents and labels:** in the reply's own "Prior record"; they are the same for this report. One item is NEW here: the 195 cases below. Nothing CHANGES A RULING.

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository.

## For the lead, before sending

1. **Stage the tree at `/home/michael/tfm_worktrees/b94r2-20261210`.** The reply names that folder, and it did not exist when I checked.
2. **Put the reply in the main tree as well.** The relay takes its request from there.
3. **Read open item 4 of the reply.** The attack's raw data has a group of cases its report does not mention. I disclosed it to Beta:
   - In 195 of 59,944 cases (194 on the round 1 code), one failed look-up or read lets a run end normally with other files in `models/reinforcement/` than a clean run leaves.
   - In 48 of them a family's archived sidecar was not found or could not be read for its score, so another family could win.
   - No wrong pair results beyond the 38 already reported.
4. **Check Alpha's position in Q4 of the reply.** I wrote that none of the remaining fault states should hold this landing. That is the attack's view of the 38 cases; for the other two states it is my wording.

## Checks

| Check | Result |
|---|---|
| s214a's working change on main `513224a`, `git apply --3way` | clean |
| `SHA256SUMS_s214a` | 21 of 21 match |
| `SHA256SUMS_s231a` | 7 files here and 9 logs in s231a's worktree match |
| The five changed tracked files against the tree s231a attacked | byte-identical |
| The attack's counts in the reply against its raw JSON files | match (1,124 / 0, 94 / 38, 1,588 / 2,144, 308) |
| Every sha256 in the reply | recomputed, matches |
| Every path in the reply | exists, apart from the lists below |

**Paths that exist only in the main tree** (git-ignored, in `logs/e2e_session/`):
- `OWNER_RULING_four_track_lanes_20261209.txt`
- `OWNER_RULING_lead_recommends_20261207.txt`
- `OWNER_RULING_open_questions_20261209.txt`
- `OWNER_RULING_owner_questions_batch2_20261207.txt`

**Paths that exist only in agent work folders:** the seven evidence logs of s231a and s214a (git-ignored). They are lost if those folders are cleaned up.

**Path that does not exist yet:** the staging folder.

## What I was unsure of

- **The seven test gaps.** The attack said to add the cases or disclose them. The brief allowed no code change, so they are disclosed, and Q5 asks Beta whether any must move into `tests/`.
- **"Catch all seven mutants".** The attack report says its own cases do this, but I found no log of that run. The reply says so.
- **Step 5's exit code 3.** The owner ruled "non-zero". The number 3 comes from the B109 request. The reply words it that way.
- **Round 1 files in the package.** I kept `package_s206a.diff` and `SHA256SUMS_s206a`, because the brief said to copy s214a's untracked files. They are superseded and can be left out of the landing. The package list would then need an update.
- **`READY_s206a.md` still holds the wrong `--regrade` sentence** (line 15). I did not edit it, because its hash is recorded. The reply carries the correction.

## git status --porcelain

```text
 M meta_prediction_optimizer_anti_overfit.py
 M tests/test_ch14_diag_land_defaults.py
 M tests/test_flag_model_binding.py
 M tests/test_r19_score_carryover.py
 M tests/test_step5_old_vmap_guard.py
?? docs/drafts/step5_b94_20261210/
?? docs/exchange/to_beta/X-B94-COMPARE_R2_ALPHA_REPLY_step5_failed_family_package.md
?? tests/test_b94_compare_failure_paths.py
?? tests/test_b94_pair_restore.py
```

The folder `docs/drafts/step5_b94_20261210/` holds 27 files, this one included.
