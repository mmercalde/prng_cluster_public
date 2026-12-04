# Audit pass 2: git objects not on any ref (2026-12-04)

TFM | 2026-12-04 11:00-11:50 PST | Task s96a-gitpass2, prepared by Claude (Team Alpha) for Michael. Row C16 of
`docs/TODO_CONSOLIDATED.md` section 0b (main `549b73a`).
Owner, 2026-12-04 07:03: "I want to make 100% certain NOTHING gets ommitted like self play previously.NOTHING!!!"
**Read-only.** In the main repository `/home/michael/distributed_prng_analysis` only read commands were run (no gc, prune,
stash pop/drop, checkout, reset, fetch or write). Scratch output went to `/tmp/s96a` and `/tmp/s96a_scripts`. Nothing
committed, pushed or launched; no rig or GPU touched. Nothing here is a ruling. A recorded item is a status, not a finding.

## Prior record

**Searches run** (worktree `/mnt/scratch/tfm_worktrees/s96a` at `549b73a`)
- `/bin/grep -l -e PATTERN docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
  docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (the `docs/TB_RULING_*` glob includes the 11
  `TB_RULING_REQUEST_*` files), and `/bin/grep -rl -e PATTERN docs/exchange/ docs/drafts/`, for each PATTERN in:
  `fsck`, `unreachable`, `git stash`, `reflog`, `dangling`, `ls-remote`, `631c850\|7137c95`, `ch1-closure-edits-temp`,
  `s167-clean`, `3edfdf9\|55262a7\|66462fb`, `fd9905f\|s85b_oldsuites`, and `Numpy is not available`.
  Hits on the generic words (`unreachable` 22/9/39, `dangling`) were read: they are about code paths and survivors,
  not git objects, except the ones listed next.
- Read first, as the task says: `docs/TODO_CONSOLIDATED.md` section 0b (lines 106-199) and
  `docs/drafts/item6_v1/AUDIT_UNLANDED_BRANCHES_20261204.md` (prior record, refs table, "Not searched").

**Documents found that already record the subject**
- `docs/TODO_CONSOLIDATED.md` row C16 (this pass, owed); rows C7 (Step 2-3 batch records of `2b71e40`), C8 (Step 3
  stale-chunk records of `b7f2a8c`), A9 and C14 (`s173_pre_split_backup`), B36 (`TFM_RIG_PROFILE=config` plus set id).
- `docs/drafts/item6_v1/AUDIT_UNLANDED_BRANCHES_20261204.md:13` (stash empty), `:377` (52 unreachable commits, listed,
  not compared); `docs/drafts/item6_v1/AUDIT_UNLANDED_WORKTREES_20261204.md:223` (`git stash`, 0 entries).
- `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:2239` (the pristine chapter at `81ef3f1` "via `git stash`" used as a clean
  control; that stash is `dc26c6d` below).
- `docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:3148` N-03 (Step 3 on rigs, "Numpy is not available", ≤2025-12-18); the
  714 MB blob `6aa35ac` below is output of that failure class.
- Commit messages: `2d3e34c` (s166 warm-start params restored), `4f2648e` (s167 "remove watcher warm-start leak"),
  `bdd36b4` (S172 D5 C2 on main), `b7f2a8c` (Step 3 stale-chunk fix), `935a04b` (s161 PWC TCP transport).
- No hit for `ls-remote`. No document compares the unreachable commits, the reflog-only commits or the dangling blobs.

**Labels.** Every item below is `ALREADY RECORDED` (row or file cited) or `NEW` (marked NO ROW). CHANGES A RULING: none.

**Not searched:** see the last section.

## Method (exact commands, all read-only)

Run in `/home/michael/distributed_prng_analysis` unless stated; `S=/tmp/s96a`.

1. `git fsck --unreachable --no-reflogs --no-progress` → 52 commits, 28 trees, 3,836 blobs.
   `git fsck --unreachable --no-progress` (reflogs count as roots) → 24 commits, 14 trees, 25 blobs.
   `git fsck --dangling --no-progress` → 12 commits, 1 tree, 14 blobs. `git count-objects -vH` → 5,214 loose, 2 packs.
   The 52 minus the 24 = **28 commits held only by a reflog**; mapped to reflog files with
   `awk '{print $1; print $2}'` over every file under `.git/logs` and `.git/worktrees/*/logs`.
2. Object sets: main history `git rev-list --objects main` (9,810 ids); main now `git ls-tree -r main` (3,050 blobs);
   branches and tags `git rev-list --objects <every ref in refs/heads, refs/remotes, refs/tags except the three mains>
   --not main` (406 ids); worktree HEADs `git worktree list --porcelain` (67 distinct HEADs, 0 objects beyond main and
   branches).
3. Per unreachable commit (`/tmp/s96a_scripts/analyze.py`): `git show -s` for date and subject; `git diff-tree -r
   --no-renames <parent1> <commit>` for files; each new blob classed MAIN_NOW, MAIN_HIST, BRANCH or NOWHERE against
   the sets in 2. Superseded copies: same subject searched on main with `git log main --fixed-strings --grep`, then
   `git patch-id --stable` and tree id compared.
4. Content check for every NOWHERE blob: line containment (each non-blank added line looked for in main's file now and
   in every version of that path in main's history; `contain.py`, `blobcontain.py`); misses read by hand.
5. Stash: `git stash list` in the main repo and in each of the 332 `.git` dirs or files found by
   `find ~/tfm_worktrees /mnt/scratch/tfm_worktrees ~/.local/state/api-agents/worktrees -maxdepth 3 -name .git`.
   For the 16 standalone clones among them: `git rev-list --all --reflog` plus `git fsck --unreachable --no-reflogs`
   in the clone, each id tested with `git -C <main repo> cat-file -e`.
6. Dangling blobs and trees not held by any of the 52 commits: unreachable blobs and trees minus
   `git rev-list --objects <the 52> --not main <refs>` → 16 blobs, 2 trees. Each peeked (`git cat-file blob | head`,
   `file`). Copies on disk: `find /home/michael /mnt/scratch -xdev -type f -size <exact bytes>c` for the 16 sizes
   (131 candidates), then `git hash-object --stdin-paths`. Loose-object mtime by `stat`; packed one located with
   `git show-index < pack-*.idx`.
7. Remotes: `git ls-remote origin`, `git ls-remote public` (read-only network call to GitHub), each ref compared with
   the local remote-tracking ref and `git cat-file -e`.

Per-file appendix (every file of every unreachable commit, with blob id and class; the 5,169 `zmq_chunk_payloads/*`
files of `5e3e78c` collapsed to one line with the command that lists them):
`docs/drafts/item6_v1/audit_pass2_git_objects/U52_FILES.tsv` (186 rows) and `U52_COMMITS.tsv` (52 rows).

## Summary

| Surface | Count | Content that exists nowhere else and has no superseding version |
|---|---|---|
| Unreachable commits (no reflog) | 52: 28 reflog-only (19 G1 duplicates and 9 others), 24 dangling (exactly 12 stash WIP/index pairs; every "index on" commit has an empty diff against its base) | none in source or docs; one alternative hunk (s166, row U3 below) and runtime artefacts of `5e3e78c` |
| Stash entries (main repo, 332 worktree/clone dirs) | 0 live entries anywhere | — |
| Dropped stashes found as objects | 12 pairs in the main repo (the 24 above), 1 pair in clone `land-s94` | none |
| Dangling blobs/trees with no commit | 16 blobs, 2 trees | one data blob, `6aa35ac` (714 MB, 2025-12-12 Step 3 output) |
| Remote branches not fetched | 0 (origin 22 refs, public 12 refs; every one equals the local ref and the object is present) | — |

Result: **no source code or document text was found that exists only in a git object and is not on main in the same or
a later form**, with two qualifications stated in full in the next table (U3 hunk; data blobs).

## Everything that exists NOWHERE ELSE (as this exact object)

"Nowhere else" = the exact blob is not in main's history, not on any branch or tag, and (dangling blobs) no file with
the same git hash was found on disk by the size-then-hash scan of step 6. The last column says whether its *content*
survives in another form.

| # | Path | What it is | Object id(s) | Date | Content elsewhere? | 0b row |
|---|---|---|---|---|---|---|
| U1 | `zmq_chunk_payloads/*` (5,169 files), `zmq_job_queue.db.stale_23846e2c` (829facf2), `bidirectional_survivors_all.npz.ckpt.tmp.npz` (eb88eb78) | Runtime artefacts committed by mistake in commit `5e3e78c`; HEAD reflog shows `reset: moving to HEAD~1` six minutes later; the code was recommitted as `935a04b` | commit `5e3e78c0fc9b` | 2026-04-03 20:11 | Code: yes (its 31 non-artefact blobs are MAIN_NOW or MAIN_HIST). Artefacts: no (contents not inspected) | NO ROW (NEW) |
| U2 | `README.md` | "A distributed system" → "An agnostic distributed system" (GitHub web edit on public) | blob `6dcf8d9e61`, commit `7b60b3c21e88` | 2026-04-04 15:53 | Yes: main `README.md:4` "An agnostic distributed system…" | NO ROW (superseded) |
| U3 | `window_optimizer_bayesian.py`, `agent_manifests/window_optimizer.json` (×2), `agents/watcher_agent.py` | s166 warm-start trio, pushed to origin/main and public/main 2026-04-22/23, then origin/main moved to `3fdf434` (not a descendant) on 2026-04-30 and local main reset to origin/main 2026-05-03 (reflog lines quoted in U52_COMMITS) | commits `66462fbf3b46`, `55262a78a7ea`, `3edfdf94eb97`; blobs `cc7dea8bf4`, `3dd23cb7c9`, `939e652a73`, `ceaa36d901` | 2026-04-22 to 04-23 | Watcher hunks: yes (main `agents/watcher_agent.py:2597-2602` full `_INTERNAL_ONLY_PARAMS` set; `:2635` skips None). **Bayesian hunk: no.** `55262a7` converts a stored session list (`['evening']`) to an Optuna index; main reads `warm_start_session_idx` directly (`window_optimizer_bayesian.py:924`) and carries it as a typed param (`agents/watcher_applied_types.py:67`). Main took a different route (`a6bc546`, `4f2648e`, `2d3e34c`) | NO ROW (NEW; superseded design, the one hunk with no copy) |
| U4 | `tests/test_s172_phase5_d5_process_sharded.py` | D5 C2 test, version before 4 comment/label wordings changed | blob `5df76a23fa`; commits `631c85077681`, `7137c9540d68` (same tree) | 2026-07-26 | Yes: `bdd36b4` differs from `631c850` by those 4 lines only (`git diff 631c850 bdd36b4`) | NO ROW (superseded) |
| U5 | `docs/CHAPTER_1_WINDOW_OPTIMIZER.md` | Dropped stash "On main: ch1-closure-edits-temp" | blob `7b2d06cdde`, stash `dc26c6dee7e7` | 2026-08-02 09:44 | Yes: all 347 added lines are in some version of the chapter on main | ALREADY RECORDED (`CHAPTER_1_WINDOW_OPTIMIZER.md:2239`) |
| U6 | `miner/range_miner_coordinator.py` | Dropped stashes, S172 staging back-pressure drafts | `0786ea1` (blob `772ff77027`), `aa3f0f6` (`338b7c6e52`), `d5fb8a4`, `6ddae11`, `7cfd600`, `c017a26` (all four `97b61c4428`, identical) | 2026-08-04 to 08-05 | Yes: `772ff77` fully contained; `97b61c4` misses 2 lines and `338b7c6` 14, all earlier wordings of `_resume_margin` / capacity-release code that main has (`range_miner_coordinator.py:4929-4996`, `:5380`) | NO ROW (superseded) |
| U7 | `run_step3_full_scoring.sh`, `full_scoring_worker.py`, three tests | Dropped stash in worktree `api-agents/worktrees/20261203-141431-s85b_oldsuites` (s81b/s83b intermediate) | stash `fd9905f60` (+ index `1311e80`); blobs `8d324170a4`, `9d4ab88a1c`, `24f2466868`, `b093522d18`, `e6124af5f2` | 2026-12-03 14:14 | Yes: each of the 5 blobs exists as a file (8-18 copies) under `api-agents/worktrees/20261203-123434-s83b_stalechunkf/` and `/mnt/scratch/s85_combined/*`; landed form `b7f2a8c` | ALREADY RECORDED (C8) |
| U8 | `docs/TODO_CONSOLIDATED.md` | Dropped stash in clone `/mnt/scratch/tfm_worktrees/land-s94` (section 0b draft). **Its objects are only in that clone's object store, not in the main repo** | stash `a631d7024db9`, index `6af6b033588b` | 2026-12-04 10:42 | Yes: 87 of 90 added lines on main `549b73a`; the 3 others reworded there (`:96`, `:179`, C15 row) | NO ROW (superseded by `549b73a`) |
| D1 | `run_step3_full_scoring.sh` | s57f drafts | `06516a8626`, `94f7d41cdb` | loose 2026-12-02 13:18, 13:15 | Yes: main has B-1 allow-list (`:407-416`) and W-1a refusal (`:70-75`) in set-u-safe form | ALREADY RECORDED (C7) |
| D2 | `ramdisk_preload.sh`, `run_scorer_meta_optimizer.sh` | s57f W-1a drafts | `47741a0773`, `77cc4c7311` | 2026-12-02 13:15 | Yes: main `ramdisk_preload.sh:25-31`, `run_scorer_meta_optimizer.sh:94-98` | ALREADY RECORDED (C7; also answers part of B36, below) |
| D3 | `tests/test_s57f_step23_fixup.py` | s57f test drafts | `abbb420254`, `c2768bc9a4` | 2026-12-02 13:18, 13:15 | Yes: main file; 1 and 5 lines differ (draft mutant/reference strings) | ALREADY RECORDED (C7) |
| D4 | `docs/drafts/step06_v1/READY_STEP23_BATCH_V2_20261202.md` (draft) | s57f READY, earlier state | `53cc3f38f0` | 2026-12-02 13:52 | Yes: all 326 lines in `~/tfm_state_backup/worktrees/sub/20261202-130449-s57f_step23fix/drafts/step06_v1/READY_STEP23_BATCH_V2_20261202.md` | ALREADY RECORDED (C7) |
| D5 | `STEP23_BATCH_V2_20261202.patch` (drafts) | Combined Step 2-3 patch, three earlier states | `1a416ffa82`, `cd35523d76`, `ef0b82d150` | 2026-12-02 13:18-13:52 | Yes: `1a416ff` fully in the backup copy of the final patch; the other two miss 48 and 19 lines, all draft hunks of D1/D2 | ALREADY RECORDED (C7) |
| D6 | `persistent/pwc_worker_service.py` | PWC backup stage 2b drafts (pass-through form) | `4fbd3a64f3`, `eae338ffd7` | loose 2026-11-20 14:40 | Yes, in a later stricter form: main `persistent/pwc_worker_service.py:587-611` requires both `window_anchor` and `generator_phase`. `4fbd3a6` also on disk as `/mnt/scratch/tfm_worktrees/pwc-offset/logs/stage2b_mutants/ws.keep` | NO ROW (stage 2b landed) |
| D7 | `sieve_filter.py` | Pre-stage-2b copy | `7c6dc60f64` | 2026-11-20 14:40 | Yes: every line in some main version; also `pwc-offset/logs/stage2b_mutants/sf.keep` | NO ROW (superseded) |
| D8 | trees | Root tree (2,116 entries) and `persistent/` subtree written 2026-11-20 in the pwc-offset stage 2b mutant work | `2cf4d7cf48`, `12aca1f764` | 2026-11-20 14:40 | Every blob in them is on main or a branch except D6 `4fbd3a6` and D7 | NO ROW |
| D9 | (no path; JSON array) | Step 3 scored-survivor output: 406,211 rows, java_lcg mod 1000, worker `rig-6600`, last timestamp 1765604753 (2025-12-12 21:45 PST); 58,572 rows carry `"error"` (e.g. "Numpy is not available") | `6aa35ac3d6c3`, 714,239,276 bytes, in `pack-7e8bae23…` (pack dated 2025-12-13) | 2025-12-12 | **No copy found.** Data, not source. Main's `6490771` (2025-12-13) records "395,211 survivors with 46 features" | ALREADY RECORDED as an event (`REGISTER_GPU_FAULT_PRIOR_WORK.md:3148` N-03); the data itself NO ROW |

Not "nowhere else" (every blob on main or a branch), listed for completeness: D10 `97e1a24615`
(`tests/test_step2_b17_results_tree.py` draft, 22 copies under `~/tfm_state_backup/worktrees/sub/2026120*`, 1 line
differs from main; C7) and D11 `d607461e4f` (`WATCHER_HANDDOWN_V2_20261202.patch`, 9 copies on disk, all 42 added lines
in main `agents/watcher_agent.py`; C7).

**B36 status (a check, not a finding).** B36 says "`TFM_RIG_PROFILE=config` plus set id not refused … UNVERIFIED whether
fixed in `2b71e40`". Main `549b73a` refuses it in all three shells: `ramdisk_preload.sh:25-31`,
`run_scorer_meta_optimizer.sh:94-98`, `run_step3_full_scoring.sh:70-75` (marker `[s57f W-1a]`). The other B36 parts
were not checked.

## Superseded copies (grouped)

| Group | Unreachable commits | Superseded by (on main) | Evidence |
|---|---|---|---|
| G1 S161/S162 rebase duplicates, 2026-04-04 | `0173333`(tree = `b7d06c3`), `c02cf2a`/`0c084f2`, `bb50c28`/`2447ce1`, `b43045c`/`10871b8`, `3834e1f`/`b89b33a`, `e55a55e`/`bd6d880`, `5d4a707`/`c2a59cc`, `270d3b1`/`b3c3207`, `40f37f7`, `b0aeec3`/`d6069dd`, `9ce387c` | `b7d06c3`, `9134ac0`, `025497e`, `716e641`, `6432a48`, `2fa4851`, `c4d4e9a`, `64d0307`, `7ea1783`, `4e431fd`, `135a8ba` | same `patch-id --stable` and same tree for every pair (except `0173333`: same tree, different patch). Held by main HEAD/main/public-main reflogs |
| G2 S161/S162 dropped stashes | `c0690da`+`1313a86`, `42256b7`+`436dc93`, `1f8bba3`+`adfe4d4`, `f2dfa8c`+`b5e21dc` | — | every blob MAIN_NOW or MAIN_HIST (U52_COMMITS) |
| G3 s161 artefact commit | `5e3e78c` | `935a04b` | see U1 |
| G4 s166 warm-start trio | `66462fb`, `55262a7`, `3edfdf9` | design route `a6bc546`, `4f2648e`, `2d3e34c` | see U3 |
| G5 s167-clean carry-forward | `f292212` (reflog of `s167-clean` only) | main history + `s173_pre_split_backup` | 25 MAIN_NOW, 13 MAIN_HIST, 19 BRANCH (on `s173_pre_split_backup`; rows A9, C14), 0 NOWHERE |
| G6 S172 D5 C2 | `7137c95`, `631c850` | `bdd36b4` | see U4 |
| G7 S172 back-pressure | stashes `0786ea1`, `aa3f0f6`, `d5fb8a4`, `6ddae11`, `7cfd600`, `c017a26` (+ six index commits); `7fc8210` | `7c4f11b` and later | U6; `7fc8210`'s 9 blobs all MAIN_HIST |
| G8 Chapter 1 stash | `dc26c6d` (+ `7243962`) | main chapter history | U5 |
| G9 Step 3 stale-chunk stash | `fd9905f` (+ `1311e80`) | `b7f2a8c` | U7 |
| G10 land-s94 stash (clone only) | `a631d70` (+ `6af6b03`) | `549b73a` | U8 |
| G11 Step 2-3 batch drafts (dangling) | blobs D1-D5, D10, D11 | `2b71e40` | C7 |
| G12 PWC stage 2b drafts (dangling) | blobs D6, D7, trees D8 | main `persistent/pwc_worker_service.py` | D6 |

## Remotes

`git ls-remote origin`: 15 branches, 6 tag lines, HEAD = `549b73a`. `git ls-remote public`: 5 branches, 6 tag lines,
HEAD = `549b73a`. Every remote ref equals the local remote-tracking ref and the object is present locally; no local
remote-tracking ref is missing on its remote; no `refs/pull/*` or other namespace was advertised. Nothing unfetched.

## Object ids to preserve, and how to export each (read-only)

**Risk, measured (not a finding about content).** The repo runs git 2.34.1 with every `gc.*` key unset, so defaults
apply: reflog entries for unreachable commits expire after 30 days, unreachable objects are pruned after 2 weeks, auto-gc
at 6,700 loose objects; 5,214 are loose now (`git count-objects -vH`). The reflog entries holding the 28 reflog-only
commits date from 2026-04-03 to 2026-08-06, all past 30 days, so the next `git gc` (manual or auto after a commit) can
drop G1-G8 and D9. Whether auto-gc triggers on the next commit is UNVERIFIED (it estimates from one object directory).

Must-preserve (exist nowhere else as objects; content not fully elsewhere): `6aa35ac3d6c370f1bbe345ae88df879d5fe1236b`
(D9), `55262a78a7ead2c1c0b68c4e2ce7478742368c23` with `66462fbf3b46c2accdf6bf08198a92ad6ca7b874` and
`3edfdf94eb979c2988af7c37332ab3b171ad54fe` (U3), `5e3e78c0fc9b862409b9ad81749230932f20c74f` (U1 artefacts).
Preserve-to-be-safe (superseded, kept so the owner decides): every other id in `U52_COMMITS.tsv`, the 18 dangling ids
in table rows D1-D8, D10, D11, and the clone-only pair `a631d7024db968247f9d800734364161bd309227` /
`6af6b033588b3e0025a344d952ca17c9ff49474a` in `/mnt/scratch/tfm_worktrees/land-s94`.

Export commands (each reads the repository and writes only the named output file; `OUT` is any folder outside the repo;
none was run except as a dry check of form on `3edfdf9`, `fd9905f` and `12aca1f`):

```
R=/home/michael/distributed_prng_analysis; OUT=/path/outside/repo
# ordinary commits (U1-U4, G1, G3-G6, 7fc8210): one mbox patch each, with author, date, message
for c in $(cut -f1 /mnt/scratch/tfm_worktrees/s96a/docs/drafts/item6_v1/audit_pass2_git_objects/U52_COMMITS.tsv | tail -n +2); do
  git -C $R format-patch -1 --binary --stdout $c > $OUT/commit_$c.patch; done
# U1 needs ~5,169 payload files; format-patch carries them; alternatively the full tree:
git -C $R archive --format=tar 5e3e78c0fc9b862409b9ad81749230932f20c74f > $OUT/tree_5e3e78c.tar
# stash commits (WIP on / On main, two parents): working-tree diff against the base
git -C $R diff --binary <stash>^1 <stash> > $OUT/stash_<stash>.patch      # dc26c6d 0786ea1 aa3f0f6 d5fb8a4 6ddae11 7cfd600 c017a26 c0690da 42256b7 1f8bba3 f2dfa8c fd9905f
git -C /mnt/scratch/tfm_worktrees/land-s94 diff --binary a631d70^1 a631d70 > $OUT/stash_a631d70.patch
# dangling blobs (D1-D7, D9-D11)
git -C $R cat-file blob <blob-id> > $OUT/blob_<blob-id>     # 06516a8 94f7d41 47741a0 77cc4c7 abbb420 c2768bc 53cc3f3 1a416ff cd35523 ef0b82d 4fbd3a6 eae338f 7c6dc60 97e1a24 d607461 6aa35ac
# dangling trees (D8)
git -C $R archive --format=tar 2cf4d7cf4818861a594f42dedb9b4ec77dea19e9 > $OUT/tree_2cf4d7cf.tar
git -C $R archive --format=tar 12aca1f7646dd41e21541a1b7b7594f5a5a4201f > $OUT/tree_12aca1f.tar
```

`git bundle create … <sha>` does **not** work for these (it refuses a bare id: "Refusing to create empty bundle",
checked on `3edfdf9`). The cheapest gc-proof hold is a ref per id (for example `git update-ref
refs/preserve/<id> <id>`), but that writes to the repository and is the owner's call; it was not run.

## Not searched

- File contents of the 5,169 `zmq_chunk_payloads/*` files and of the D9 JSON beyond counts and the first and last rows.
- Uncommitted and untracked files in the 16 clones (dirty counts seen: `land-hash-final` 18, `land-step3-fix` 16,
  `_tmp_s13b/s0_clone` 10, `sub/20261128-s6b_shadow_ref` 6, `land-s93` 4, `land-headpin` 3, others ≤2) and in the linked
  worktrees: that is the worktree audit's surface (`AUDIT_UNLANDED_WORKTREES_20261204.md`), not re-checked here.
- Clones or repositories outside `~/tfm_worktrees`, `/mnt/scratch/tfm_worktrees` and
  `~/.local/state/api-agents/worktrees` (for example `/mnt/scratch/s85_combined/*`, `~/tfm_state_backup`, home-folder
  clones named in C16); their own object stores, reflogs and stashes were not examined.
- The size-then-hash copy scan covered `/home/michael` and `/mnt/scratch` on this filesystem set (`-xdev`) and only
  exact copies; a copy under another name with different bytes would not match. A broader text grep was started and
  stopped at its 300 s limit.
- Git-ignored files outside `docs/` and `tests/` (C16's second part), the home folders C16 names, `/mnt/scratch/s91`,
  `s92`: not this pass.
- Behavioural equivalence: all "content elsewhere" judgements are by blob id, diff or line containment (which ignores
  order and duplicates); no suite was run.
- The private repository beyond `git ls-remote` (no fetch), ser8 archives, the rigs, `.127`, the Zeus host,
  `~/piece_matcher_project`.
