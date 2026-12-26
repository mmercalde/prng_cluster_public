# The training history: landing by the owner's hand (one commit)

Made by s889a, 2026-12-26, after the page of items 43 + 35. `B=` and `TREE=` are left for the lead. No agent ran any line of sections 1 to 5.

**Why by hand:** `scripts/owner_land.py:87` refuses everything under `agent_manifests/`, and it refuses a whole plan on one failed check. The package adds one line there: `"training_curves": false`. The other paths must not land apart from it: without that line in the manifest a practice retrain has no such setting to switch on.

Only Michael runs sections 1 to 5, on VM101, after the proof has passed. **No WATCHER run and no Step 5 may be going while the files are copied.** Nothing is switched on for real draws.

## For the lead and the finisher, before the owner starts

1. **The base.** On main at `B`, in a fresh tree: `git apply --check -v --whitespace=error-all package_history_land.diff`. No shift may show behind the whole row up to the attribution.
2. **Build the landing tree** on VM101 at `/home/michael/tfm_worktrees/history-land-20261226`, a fresh clone of main at `B`. Then apply the package; run `python3 -I todo_edit_history.py docs/TODO_CONSOLIDATED.md OUT --prev <hash of the landing before> --date <YYYY-MM-DD> --final` and put OUT in the place of the list; copy this folder to `docs/drafts/b128c_landing_set_s889a/`.
3. **Run the proof** (`PROOF_LIST_history.md`), fill its last column and add `PROOF_RECORD.md` to this folder and to `landing_paths.txt` (35 paths). The sum of `tests/test_practice_loop_item54.py` is in the list (s890a). Then make `landing_list.txt` and `SHA256SUMS` anew.
4. **The expected tree:** in a throwaway index of the landing tree, `git add` the paths and run `git write-tree`. `TREE=` ________

## 1. Nothing may have changed on main

```
B=________________________________________
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
git -C /home/michael/distributed_prng_analysis rev-parse HEAD
sha256sum /home/michael/distributed_prng_analysis/agent_manifests/reinforcement.json /home/michael/distributed_prng_analysis/agents/retrain_check.py /home/michael/distributed_prng_analysis/agents/watcher_dispatch.py /home/michael/distributed_prng_analysis/agents/watcher_loop.py /home/michael/distributed_prng_analysis/meta_prediction_optimizer_anti_overfit.py
pgrep -af 'watcher_agent|meta_prediction_optimizer'
```

**Stop unless:** the first and last commands print nothing; the second prints `B`; the five sums begin with `59495edc`, `40e8c6bc`, `5677ad3f`, `cf4104b7` and `4d34c320`.

## 2. The landing tree is the one that was proved

```
(cd /home/michael/tfm_worktrees/history-land-20261226 && git status --porcelain -uall | wc -l)
(cd /home/michael/tfm_worktrees/history-land-20261226/docs/drafts/b128c_landing_set_s889a && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/tfm_worktrees/history-land-20261226 && sha256sum agent_manifests/reinforcement.json agents/retrain_check.py agents/watcher_dispatch.py agents/watcher_loop.py meta_prediction_optimizer_anti_overfit.py)
```

**Stop unless:** the count is the number of lines of `landing_paths.txt` (35 with `PROOF_RECORD.md`); `SUMS-OK`; the five sums begin with `c5edd956`, `65d5adbf`, `4063b053`, `f8d66232` and `d07714ac`.

## 3. Copy

First the list and its size:

```
set -euo pipefail
cp /home/michael/tfm_worktrees/history-land-20261226/docs/drafts/b128c_landing_set_s889a/landing_paths.txt /home/michael/history_paths.txt
cat /home/michael/history_paths.txt; wc -l < /home/michael/history_paths.txt
(cd /home/michael/tfm_worktrees/history-land-20261226 && du -cb $(cat /home/michael/history_paths.txt) | tail -1)
```

Read the list: every line is a repository path. Then the copy:

```
set -euo pipefail
SRC=/home/michael/tfm_worktrees/history-land-20261226
DST=/home/michael/distributed_prng_analysis
for d in "$SRC" "$DST"; do [ -n "$d" ] && [ "$d" != / ] && [ "$d" != /home/michael ] || { echo STOP; exit 1; }; done
while read -r p; do [ -n "$p" ] || { echo STOP; exit 1; }; mkdir -p "$DST/$(dirname "$p")"; cp -p "$SRC/$p" "$DST/$p"; done < /home/michael/history_paths.txt
(cd "$DST" && du -cb $(cat /home/michael/history_paths.txt) | tail -1)
(cd "$SRC" && sha256sum $(cat /home/michael/history_paths.txt)) > /home/michael/history_sums.txt
(cd "$DST" && sha256sum -c --quiet /home/michael/history_sums.txt && echo COPY-OK)
```

**Stop unless** the two sizes are equal and `COPY-OK` is printed.

## 4. Check the copy

```
(cd /home/michael/distributed_prng_analysis && python3 scripts/todo_landing_check.py --include-untracked)
grep -n '"training_curves": false' /home/michael/distributed_prng_analysis/agent_manifests/reinforcement.json
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
```

**Stop unless:** the landing check passes; `grep` prints one line; `git status` shows ` M` for 21 package files and `docs/TODO_CONSOLIDATED.md`, `??` for `tests/test_training_curves.py` and the files of `docs/drafts/b128c_landing_set_s889a/`, and nothing else.

## 5. Add, check the tree, commit, push

```
git -C /home/michael/distributed_prng_analysis add --pathspec-from-file=/home/michael/history_paths.txt
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
git -C /home/michael/distributed_prng_analysis diff --cached --name-only | wc -l
git -C /home/michael/distributed_prng_analysis write-tree
```

**Stop unless:** `git add` printed no error; every path is staged and nothing else is changed; the count is that of `/home/michael/history_paths.txt`; `write-tree` prints the `TREE=` above. Then:

```
git -C /home/michael/distributed_prng_analysis commit -F /home/michael/distributed_prng_analysis/docs/drafts/b128c_landing_set_s889a/commit_message.txt
git -C /home/michael/distributed_prng_analysis push origin main
git -C /home/michael/distributed_prng_analysis push public main
```

## After the landing (lead)

- Remove `/home/michael/history_paths.txt`, `/home/michael/history_sums.txt`, the landing tree and the proof folders after their in-use check (proof routine item 5).
- The next landing's to-do edit fills this commit's hash into the top line and rows B111 and B128.
- The program bytes of Step 5 change, so a live model that has a recipe needs one ordinary Step 5 run before its next checked retrain.

Nothing here measures hit rate.
