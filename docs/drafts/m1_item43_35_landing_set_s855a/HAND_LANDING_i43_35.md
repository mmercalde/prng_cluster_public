# M1 items 43 and 35: landing by the owner's hand (one commit)

Made by s855a, 2026-12-25, for main `56a15b1`; brought by s863a to its place behind items 26, the join, 27, 19 and 4; package and sums made new by s866a and again by l210a; the last two reads put in by l218a; package and sums made new by l221a. `B=` is left for the lead, because other items may land first. No agent ran any line of sections 1 to 5.

**One hand commit for everything.** `scripts/owner_land.py:86` refuses `agents/watcher_agent.py`, and it refuses a whole plan on one failed check. The other paths must not land apart from it: the policy file switches on what that file does.

Only Michael runs sections 1 to 5, on VM101, after the proof has passed. **No WATCHER run may be going while the files are copied. This landing switches the loop-back ON**; the next WATCHER start from Step 1 uses it.

## For the lead and the finisher, before the owner starts

1. **The base.** On main at `B`, in a fresh tree: `git apply --check -v --whitespace=error-all package_i43_35_land.diff`. It applies without a shift behind items 26, the join, 27, 19 and 4 on `c6ed5ce`. If one of them has not landed, or a file of the package has changed otherwise, make its sum in `landing_list.txt` anew.
2. **Build the landing tree** on VM101 at `/home/michael/tfm_worktrees/i43-35-land-20261225`, a fresh clone of main at `B`. Then:
   - apply `package_i43_35_land.diff`;
   - `python3 todo_edit_i43_35.py docs/TODO_CONSOLIDATED.md OUT --date <date> --prev <hash of the landing before> --b175-words <file> --final`, then put OUT in the place of the list;
   - put the one line of `exchange/ledger_line_i4335.txt` at the end of `docs/exchange/GEMINI_LEDGER.md`;
   - copy the files to the places in the last column of `landing_list.txt`. `exchange/` and `records/` themselves do not land in this folder.
3. **The owner's words for row B175** (`--b175-words`) are those of 2026-12-25, 6:09 PM: `--b175-words B175_WORDS.txt` (it lies beside this folder in l210a's delivery and is not landed). The edit refuses `--final` without them.
4. **Fill the mark** `@MAIN_FULL@` in the READY, then make the READY's line in `SHA256SUMS` anew.
5. **Run the proof** and add `PROOF_RECORD.md` to this folder, to `landing_paths.txt`, `landing_list.txt` and `SHA256SUMS` (40 paths).
6. **The expected tree:** in a throwaway index of the landing tree, `git add` the paths and run `git write-tree`. `TREE=` ________

## 1. Nothing may have changed on main

```
B=________________________________________
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
git -C /home/michael/distributed_prng_analysis rev-parse HEAD
sha256sum /home/michael/distributed_prng_analysis/agents/watcher_agent.py /home/michael/distributed_prng_analysis/window_optimizer.py /home/michael/distributed_prng_analysis/utils/step1_search_ledger.py /home/michael/distributed_prng_analysis/watcher_policies.json
pgrep -af watcher_agent
```

**Stop unless:** the first and last commands print nothing; the second prints `B`; the sums are main's at `B`. Behind items 26, the join, 27, 19 and 4 they are `61d6c715…`, `e591d3e6…`, `ccf50bd5…` and `a5b45d22…`.

## 2. The landing tree is the one that was proved

```
(cd /home/michael/tfm_worktrees/i43-35-land-20261225 && git status --porcelain -uall | wc -l)
(cd /home/michael/tfm_worktrees/i43-35-land-20261225/docs/drafts/m1_item43_35_landing_set_s855a && sha256sum -c --quiet --ignore-missing SHA256SUMS && echo SUMS-OK)
(cd /home/michael/tfm_worktrees/i43-35-land-20261225 && sha256sum agents/watcher_agent.py window_optimizer.py utils/step1_search_ledger.py watcher_policies.json)
```

**Stop unless:** the count is the number of lines of `landing_paths.txt` (40 with `PROOF_RECORD.md`); `SUMS-OK`; the four sums are those of `landing_list.txt` (`1bfbdd7e…`, `9d5e260e…`, `44b13622…`, `39a9c7a7…`), or of the lead's new sums.

## 3. Copy

First the list and its size:

```
set -euo pipefail
cp /home/michael/tfm_worktrees/i43-35-land-20261225/docs/drafts/m1_item43_35_landing_set_s855a/landing_paths.txt /home/michael/i43_35_paths.txt
cat /home/michael/i43_35_paths.txt; wc -l < /home/michael/i43_35_paths.txt
(cd /home/michael/tfm_worktrees/i43-35-land-20261225 && du -cb $(cat /home/michael/i43_35_paths.txt) | tail -1)
```

Read the list: every line is a repository path. Then the copy:

```
set -euo pipefail
SRC=/home/michael/tfm_worktrees/i43-35-land-20261225
DST=/home/michael/distributed_prng_analysis
for d in "$SRC" "$DST"; do [ -n "$d" ] && [ "$d" != / ] && [ "$d" != /home/michael ] || { echo STOP; exit 1; }; done
while read -r p; do [ -n "$p" ] || { echo STOP; exit 1; }; mkdir -p "$DST/$(dirname "$p")"; cp -p "$SRC/$p" "$DST/$p"; done < /home/michael/i43_35_paths.txt
(cd "$DST" && du -cb $(cat /home/michael/i43_35_paths.txt) | tail -1)
(cd "$SRC" && sha256sum $(cat /home/michael/i43_35_paths.txt)) > /home/michael/i43_35_sums.txt
(cd "$DST" && sha256sum -c --quiet /home/michael/i43_35_sums.txt && echo COPY-OK)
```

**Stop unless** the two sizes are equal and `COPY-OK` is printed.

## 4. Check the copy

```
(cd /home/michael/distributed_prng_analysis/docs/drafts/m1_item43_35_landing_set_s855a && sha256sum -c --quiet --ignore-missing SHA256SUMS && echo SUMS-OK)
(cd /home/michael/distributed_prng_analysis && python3 scripts/todo_landing_check.py)
grep -n '"mode": "on"' /home/michael/distributed_prng_analysis/watcher_policies.json
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
```

**Stop unless:** `SUMS-OK`; the landing check passes; `"mode": "on"` stands in the block `step1_loopback`; `git status` shows ` M` for eleven package files, `docs/TODO_CONSOLIDATED.md` and `docs/exchange/GEMINI_LEDGER.md`, `??` for `tests/test_b175_step1_child_manifest.py`, `tests/test_watcher_b109_round_b.py` and the new documents, and nothing else.

## 5. Add, check the tree, commit, push

```
git -C /home/michael/distributed_prng_analysis add --pathspec-from-file=/home/michael/i43_35_paths.txt
git -C /home/michael/distributed_prng_analysis status --porcelain -uall
git -C /home/michael/distributed_prng_analysis diff --cached --name-only | wc -l
git -C /home/michael/distributed_prng_analysis write-tree
```

**Stop unless:** `git add` printed no error; every path is staged and nothing else is changed; the count is that of `/home/michael/i43_35_paths.txt`; `write-tree` prints the `TREE=` above. Then:

```
git -C /home/michael/distributed_prng_analysis commit -F /home/michael/distributed_prng_analysis/docs/drafts/m1_item43_35_landing_set_s855a/COMMIT_MESSAGE.txt
git -C /home/michael/distributed_prng_analysis push origin main
git -C /home/michael/distributed_prng_analysis push public main
```

## After the landing (lead)

- Remove `/home/michael/i43_35_paths.txt`, `/home/michael/i43_35_sums.txt`, the landing tree and the proof folders after their in-use check (proof routine item 5).
- The next landing's to-do edit fills this commit's hash into the top line and rows B109, B129, B175 and B210.
- **To take it back without a new landing of code:** set `step1_loopback.mode` to `"off"` in `watcher_policies.json`.

Nothing here measures hit rate.
