# B35: landing by the owner's hand

Base: 5f4d5eed2e5697acc71b9a53f84ba1bc8b1b1517

**Refitted by the finisher, 2026-12-24.** The base, the folder and the to-do hash below are for this landing. The owner runs one helper that does sections 1 to 3 up to `git add` (the form of `_briefs/20261222/stage_b150_by_hand.sh`), then his own `git commit` and the two pushes. The code files are the same bytes as in r3.

Only Michael runs these lines, on VM101, after the proof has passed. No agent ran any of them.

**Form followed:** `docs/drafts/loop_v1/registry_repair_land_20261125/OWNER_LAND_STEPS_PART2.txt`, step (b) and part 3 (folder names in short variables, `cp -p`,
`sha256sum`, `git add`, `git status`, `git commit -m`, push to both). The push is written as two lines, as asked. The whole package goes in one hand commit, as
`019c162` (B143 + B144) did: `scripts/owner_land.py:86-87` refuses `agents/watcher_agent.py` and `agent_manifests/`, and the other files must not land apart from them.

## For the lead, before the owner starts

1. Put the landing tree on VM101 at `/home/michael/tfm_worktrees/b35-land-r3j-20261223` (a tree of `5f4d5ee` with the package and the lead's to-do edit applied and this folder in it). That folder does not
   exist yet; if you use another name, change the `W=` line.
2. Add the proof record to this folder as `PROOF_RECORD.md` and renew `SHA256SUMS`. The `git add` line below takes the whole folder, so it needs no change.
3. Make the to-do edit, then put the to-do file's sha256 in three places: a new last line in `landing_sha256.txt`, `TODO_SHA256_SET_BY_LEAD` in `run_b35_proof.sh`,
   and the table below. Add the names of the edit's own files to `landing_paths.txt`. All of this comes before the proof and before `SHA256SUMS` is renewed.
4. No WATCHER run may be going while the files are copied.

## 1. Helper lines

```
cd /home/michael/distributed_prng_analysis
W=/home/michael/tfm_worktrees/b35-land-r3j-20261223
D=docs/drafts/b35_land_r3_20261223
git status --porcelain
git diff --stat 5f4d5ee HEAD -- agents/watcher_step2_pin.py agents/watcher_applied_record.py agents/watcher_applied_types.py run_scorer_meta_optimizer.sh agent_manifests/scorer_meta.json agents/watcher_agent.py tests/test_why_report_flags.py tests/test_b35_step2_pin_default.py tests/test_b35_attack_s566a.py tests/test_attack_s467a_b143_b144.py tests/test_watcher_b109_loopback.py docs/TODO_CONSOLIDATED.md
```

Both git lines must print nothing. If the second prints a file, main has changed one of these files since this set was made: stop and tell the lead.

## 2. Copy and check

```
mkdir -p $D
for f in $(cat $W/$D/landing_paths.txt); do cp -p $W/$f $f; done
[ -f $W/$D/PROOF_RECORD.md ] && cp -p $W/$D/PROOF_RECORD.md $D/
sha256sum -c $D/landing_sha256.txt
(cd $D && sha256sum -c SHA256SUMS)
```

Every line must end in `OK`. The twelve files, as they must be after the copy:

| File | | Landing | sha256 |
|---|---|---|---|
| `agents/watcher_step2_pin.py` | new | in the same commit | `256d39ca4f4cec1bb390359398c22a01cfc7799f5adca4b7c296e837525aa099` |
| `agents/watcher_applied_record.py` | changed | in the same commit | `847e062f2114c8a3e405e65669a2d5e7cde45149f0db6574a68768c2aef7b5fe` |
| `agents/watcher_applied_types.py` | changed | in the same commit | `cd4939475ee380a3d1de98e499b12807214a73407babf8ea61f8f391c6e88517` |
| `run_scorer_meta_optimizer.sh` | changed | in the same commit | `f4dacc8204a9b705d4ab7969031bab48561ef850829cb6bae1397a4ed172e30d` |
| `agent_manifests/scorer_meta.json` | changed | **by hand only** | `c7ec23a03a9448be76d537b1917a67ed3fef1bc2dec1aade679b75410d43ef5e` |
| `agents/watcher_agent.py` | changed | **by hand only** | `fa4e92573137b0e2174efe738562457cca27b9a2e9f2bc1a245dfdd52e2edcbf` |
| `tests/test_why_report_flags.py` | changed | in the same commit | `d279eec124914fdcb6021178f1d0846a3f196660591a3d237231da459e0ba27f` |
| `tests/test_b35_step2_pin_default.py` | new | in the same commit | `79da2f31816679dc125f8a1a9eee56a06aac4d30d9ff89d27ae6abda64a52fb4` |
| `tests/test_b35_attack_s566a.py` | new | in the same commit | `ecd0a3324b5e363e268862f802410a0dfe8b8842e803c25733068fffb8a11e37` |
| `tests/test_attack_s467a_b143_b144.py` | changed (r3) | in the same commit | `fcbe9a153d85ccdde1b55656bcff196df0fbf12da1e95a6445c1d28ebb4fece9` |
| `tests/test_watcher_b109_loopback.py` | changed (r3) | in the same commit | `d2fa561b1a4408b6ee222d505051f3683c43276869813760396cbd637813bac8` |
| `docs/TODO_CONSOLIDATED.md` | changed | in the same commit | `c0e6074dc09a52efa2cb54c37766f79f61495f87e26f103e0647f312716923d4` |

The files of this folder are checked by its own `SHA256SUMS`, which cannot list itself.

## 3. Add and commit

```
git add agents/watcher_step2_pin.py agents/watcher_applied_record.py agents/watcher_applied_types.py run_scorer_meta_optimizer.sh agent_manifests/scorer_meta.json agents/watcher_agent.py tests/test_why_report_flags.py tests/test_b35_step2_pin_default.py tests/test_b35_attack_s566a.py tests/test_attack_s467a_b143_b144.py tests/test_watcher_b109_loopback.py docs/TODO_CONSOLIDATED.md docs/drafts/b35_land_r3_20261223
git status --porcelain
git commit -m "B35 (B8/P1): WATCHER runs Step 2 with its input pinned by default, hand-landed (Beta X-B35-PIN-DEFAULT R1, no live objection; Claude attacks s566a, s571a; two older test files corrected, s674a, s679a; rows B34, B35, B202 to B204, B210; record docs/drafts/b35_land_r3_20261223)"
```

`git status` must show the twelve files above and files of this folder, each with `A` or `M` in the first column, and nothing else. `agent_manifests/scorer_meta.json` matches `*.json` in `.gitignore`, but it is
already tracked, so no `-f` is needed.

## 4. Push, both remotes

```
git push origin main
git push public main
```

## After the landing (lead)

- Row B202 and the top "Brought current" line say "this commit". Put the landing hash there in the next commit, or `scripts/todo_landing_check.py` fails.
- If the landing is not on 2026-12-23, the date in those two places needs the day changed first; that changes the to-do file's hash here and in the runner.
- The landing set must be byte-checked, then its proof and scratch folders removed (READY, "Folders").
