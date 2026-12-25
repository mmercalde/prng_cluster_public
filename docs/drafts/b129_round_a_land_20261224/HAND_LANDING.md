# Loop-back round A: landing by the owner's hand

Set made for: 6f70b93c201bb898f055499b6dd2f2122d0befb3 (main, B119 on it). Made by s760a, 2026-12-24. No agent ran any line of sections 1 to 5.

**One hand commit for everything**, as with B119. `scripts/owner_land.py:86-87` refuses `agents/watcher_agent.py` and `gate12_launch.sh` (`HAND_LANDED_FILES`; `check_governed`, `:536-551`); the package touches nothing under `agent_manifests/` or `miner/` and no file of `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`). The other ten repository files and this folder must not land apart from those two: the tests and the to-do row describe them.

Only Michael runs sections 1 to 5, on VM101, after the proof has passed. **No WATCHER run may be going while the files are copied.**

## For the lead and the finisher, before the owner starts

1. **Give row Bxxx its number** (round A's L21) in `todo_edit.diff`, in both places it says `Bxxx` (the new row and the note on row B129) and in the top "Brought current" line. Then renew the to-do file's hash in `landing_sha256.txt` and in the table below, and `SHA256SUMS`.
2. If anything lands on main before this set, remake `todo_edit.diff` on that commit (the top lines and the "this commit" of row B119 move), and change `B=` below.
3. Build the landing tree on VM101 at `/home/michael/tfm_worktrees/b129-round-a-land-20261224`: main at `B`, then `package_A-G_s749a.diff`, `package_A-W_s749a.diff`, `todo_edit.diff` (in that order; A-W then A-G gives the same tree), then this folder as `docs/drafts/b129_round_a_land_20261224/`. With another path, change `SRC` in `land_copy_round_a.sh` and `W=` below.
4. Run the proof (`PROOF_LIST_round_a.md`). Add `PROOF_RECORD.md` to this folder (it is already the last line of `landing_paths.txt`; the copy stops while it is missing), then renew `SHA256SUMS`.
5. **The expected tree is left open for the finisher:** after step 4, in a throwaway index of the landing tree, `git add` the paths of `landing_paths.txt` and run `git write-tree`; write the result here: `TREE=` ________. Section 4 checks it.
6. Proof and scratch folders of the landing are removed after the byte check (proof routine item 5); name them in the proof record.

## 1. Nothing may have changed on main

```
B=6f70b93c201bb898f055499b6dd2f2122d0befb3
git -C /home/michael/distributed_prng_analysis status --porcelain
git -C /home/michael/distributed_prng_analysis rev-parse HEAD
sha256sum /home/michael/distributed_prng_analysis/agents/watcher_agent.py /home/michael/distributed_prng_analysis/gate12_launch.sh /home/michael/distributed_prng_analysis/docs/TODO_CONSOLIDATED.md
pgrep -af agents/watcher_agent.py
```

**Stop unless:** the first and last lines print nothing; the second prints `6f70b93c201bb898f055499b6dd2f2122d0befb3`; the hashes are `27bb23b735a632c9d742d3fa861cc713255cf15c2fed2d27d20cfee86b3089a9` (`agents/watcher_agent.py`), `4c51bfa499feef2aca1c2778f08f3a9a24ddc101f5f24f47f7efd57c5c73f942` (`gate12_launch.sh`) and `0ecaa54ac7fcc5203c931adac5b3ef72bc99ddf1431754c88301ffa26166a626` (`docs/TODO_CONSOLIDATED.md`). Anything else: stop and tell the lead.

## 2. The landing tree is the one that was proved

```
W=/home/michael/tfm_worktrees/b129-round-a-land-20261224
(cd /home/michael/tfm_worktrees/b129-round-a-land-20261224 && sha256sum -c docs/drafts/b129_round_a_land_20261224/landing_sha256.txt)
(cd /home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_land_20261224 && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
bash /home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_land_20261224/land_copy_round_a.sh --list
```

**Stop unless:** every line of the first check ends in `OK` (12 lines); the second prints `SUMS-OK`; the list ends with `files: <n>` equal to the number of lines of `landing_paths.txt`, and no `STOP` line. Read the list and its size before section 3.

## 3. Copy

```
bash /home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_land_20261224/land_copy_round_a.sh --copy
```

**Stop unless** the last line is `size check: OK`.

## 4. Check the copy

```
(cd /home/michael/distributed_prng_analysis && sha256sum -c docs/drafts/b129_round_a_land_20261224/landing_sha256.txt)
(cd /home/michael/distributed_prng_analysis/docs/drafts/b129_round_a_land_20261224 && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/distributed_prng_analysis && python3 scripts/todo_landing_check.py)
git -C /home/michael/distributed_prng_analysis status --porcelain
```

**Stop unless:** 12 lines `OK`; `SUMS-OK`; the landing check ends `todo landing check: pass against base HEAD` (a `NOTE ... C2 line ...` for row B129, which says "this commit", is expected); and `git status` shows exactly ` M` for `agents/watcher_agent.py`, `gate12_launch.sh`, `docs/TODO_CONSOLIDATED.md`, `tests/test_watcher_b109_loopback.py`, `tests/test_why_report_flags.py`, `tests/test_attack_s467a_b143_b144.py`, `docs/drafts/watcher_b109_20261210/attack5_s211a.py`, `docs/drafts/watcher_b109_20261210/attack6_s220a.py`, `docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py`, and `??` for `scripts/gate12_coordinator_witness.py`, `tests/test_gate12_b109_round_a.py`, `tests/test_watcher_b109_round_a.py`, `docs/drafts/b129_round_a_land_20261224/`. Nothing else.

## 5. Add, check the tree, commit, push

```
git -C /home/michael/distributed_prng_analysis add --pathspec-from-file=/home/michael/distributed_prng_analysis/docs/drafts/b129_round_a_land_20261224/landing_paths.txt
git -C /home/michael/distributed_prng_analysis status --porcelain
git -C /home/michael/distributed_prng_analysis diff --cached --name-only | wc -l
git -C /home/michael/distributed_prng_analysis write-tree
```

**Stop unless:** `git add` printed no error (an ignored path is refused, not skipped); `git status` shows every path staged and nothing unstaged or untracked; the count equals the number of lines of `landing_paths.txt`; `write-tree` prints the `TREE=` of step 5 of the lead's list. Then:

```
git -C /home/michael/distributed_prng_analysis commit -m "B129 loop-back round A: WATCHER packages A-W and A-G, switch step1_loopback off; Gate 12 section 5 releases the fleet only on the witness script, hand-landed (attacks s721a, s731a, s756a; Beta X-B129-ROUND-A R1, no LIVE objection; READY r5 s760a; row B129, new row Bxxx; record docs/drafts/b129_round_a_land_20261224)"
git -C /home/michael/distributed_prng_analysis push origin main
git -C /home/michael/distributed_prng_analysis push public main
```

Replace `Bxxx` in the message with the number the lead gave.

## The repository paths after the landing

| File | | Landing | sha256 | Lines |
|---|---|---|---|---|
| `agents/watcher_agent.py` | changed | **by hand only** (`owner_land.py:86`) | `ee16f704745b2ffd7e52f56f9673eaaf15ab1237463d949f68769be68932e71c` | 5932 |
| `gate12_launch.sh` | changed | **by hand only** (`owner_land.py:86`) | `e0d6c3c0b96e119a74777f79f3aaa77118d2421b7165fccb906388968ebf3ec8` | 536 |
| `scripts/gate12_coordinator_witness.py` | new | in the same commit | `a7ad4683b80fa229c8c39de7dca5a8c5fa921f341e0857e24d03d0330a4e1064` | 114 |
| `tests/test_gate12_b109_round_a.py` | new | in the same commit | `99e4d6efcdb6d605407cd2302034b2854ab21c65b486f7372e09db5519814cec` | 352 |
| `tests/test_watcher_b109_round_a.py` | new | in the same commit | `9ba6ba24dc50bacaa7a14d96233d4aa07a65d5b6d5b0e4ef43a58c707401b411` | 1455 |
| `tests/test_watcher_b109_loopback.py` | changed | in the same commit | `e91a623b884688eef1ae3b8c8e910223bde3af0b0130b84aef2eb3a329a71c83` | 2452 |
| `tests/test_why_report_flags.py` | changed | in the same commit | `2aff153bd616ce9aa145d0ca7990f625268e2a305e16a4d9ad78ac30020165b1` | 1946 |
| `tests/test_attack_s467a_b143_b144.py` | changed | in the same commit | `2d6aec889e992160c1cdda9dcfdf15b02e8fa6a16180be340ca6861c3024a021` | 250 |
| `docs/drafts/watcher_b109_20261210/attack5_s211a.py` | changed | in the same commit | `856876b1f9a3f6f24a4917480a525bc18e808c81caabe8a4c8705fbbbebd7ec7` | 740 |
| `docs/drafts/watcher_b109_20261210/attack6_s220a.py` | changed | in the same commit | `823ee948b89cc474c02a5789afd17b9d7290af063841954edf6278ebfccdaf94` | 615 |
| `docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py` | changed | in the same commit | `94dff24be4c1169350fb8d37611d60452b99b85dbd51ebb1faa30f8a9491ed90` | 166 |
| `docs/TODO_CONSOLIDATED.md` | changed | in the same commit | `376f4b1e394609110467e8985314eac8639fd28af47e3784b39cba33c57e16e5` (changes with step 1 of the lead's list) | 1128 |

The files of this folder are checked by its own `SHA256SUMS`, which cannot list itself. The launcher (`gate12_launch.sh`) lands with the witness script in the same commit.

## After the landing (lead)

- Row B129's note and the top "Brought current" line say "this commit". Put the landing hash there in the next commit, or `scripts/todo_landing_check.py` fails (C2 for the row).
- Run `tests/test_stage4_miner_launch.py` and `tests/test_s172_phase4_coordinator.py` on the landed commit (`PROOF_LIST_round_a.md`).
- After the byte check, remove the landing tree, the proof clones and scratch named in the proof record, on every machine (proof routine item 5).
