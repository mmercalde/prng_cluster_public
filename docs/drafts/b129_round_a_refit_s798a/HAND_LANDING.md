# Loop-back round A: landing by the owner's hand (refitted behind M1 items 25, 7, 45 and 17)

Set made for: main **after** items 25, 7, 45 and 17 have landed (sha not known when this was written: `B=` below is left for the lead). Made by s760a on `6f70b93`, brought up to date by s798a, 2026-12-24, on `ebb6f68` plus the five packages of those items. No agent ran any line of sections 1 to 5. s760a's version is `docs/drafts/b129_round_a_land_20261224/HAND_LANDING.md` and stays as it is.

**One hand commit for everything**, as with B119. `scripts/owner_land.py:86-87` refuses `agents/watcher_agent.py` and `gate12_launch.sh` (`HAND_LANDED_FILES`; `check_governed`, `:536-551`); the package touches nothing under `agent_manifests/` or `miner/` and no file of `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`). The other repository files and the two record folders must not land apart from those two: the tests and the to-do rows describe them. s798a did not read `owner_land.py` again; these line numbers are s760a's.

Only Michael runs sections 1 to 5, on VM101, after the proof has passed. **No WATCHER run may be going while the files are copied.**

## For the lead and the finisher, before the owner starts

0. **The two strings: decided by the lead, 2026-12-24 2:18 PM.** They follow the refit; the change (two lines of recorded context, no program line) is in `package_A-S_s798a.diff`, and the sums here and in `landing_sha256.txt` are of the file with it.
1. **Remake `todo_edit.diff` on main at `B`** from `ROWS_B227_B228.md` (rows B227 and B228 after row B226; the note on row B129; a new top line; the "this commit" of the last landing's row and top line get that landing's hash). Then renew the to-do file's hash in `landing_sha256.txt` and in the table below, and `SHA256SUMS`. The hash written now, `57eabdf1...`, is for the edit on `ebb6f68` only.
2. Check on main at `B` that `agents/watcher_agent.py` is `2e5cf0e305bce125a2a6025e3e24258da9be2440a9902ab0da1aed201b0d6b0b` and `gate12_launch.sh` is `e86463d27baefdeb22dd8c9aaaabaa10cd3ca926d9de7bfda8a2473ba3894aa2` (the files of item 45 as s798a built them). If not, this set does not fit that main: stop and tell the lead.
3. Build the landing tree on VM101 at `/home/michael/tfm_worktrees/b129-round-a-land-20261224` (a tree of that name made on `6f70b93` is not this one: remove it first, after its in-use check): main at `B`, then `package_A-G_s798a.diff`, `package_A-W_s798a.diff`, `package_A-S_s798a.diff`, `todo_edit.diff` (in that order; A-W then A-G gives the same tree; A-S after both), then s760a's folder as `docs/drafts/b129_round_a_land_20261224/` (unchanged, with its `attack_s756a/`) and this folder as `docs/drafts/b129_round_a_refit_s798a/`. With another path, change `SRC` and `LIST` in `land_copy_round_a.sh` and `W=` below.
4. Run the proof (`PROOF_LIST_round_a.md` in this folder). Add `PROOF_RECORD.md` to this folder (it is the last line of `landing_paths.txt`; the copy stops while it is missing), then renew `SHA256SUMS`.
5. **The expected tree is left open for the finisher:** after step 4, in a throwaway index of the landing tree, `git add` the paths of `landing_paths.txt` and run `git write-tree`; write the result here: `TREE=` ________. Section 5 checks it.
6. Proof and scratch folders of the landing are removed after the byte check (proof routine item 5); name them in the proof record.

## 1. Nothing may have changed on main

```
B=________________________________________
git -C /home/michael/distributed_prng_analysis status --porcelain
git -C /home/michael/distributed_prng_analysis rev-parse HEAD
sha256sum /home/michael/distributed_prng_analysis/agents/watcher_agent.py /home/michael/distributed_prng_analysis/gate12_launch.sh /home/michael/distributed_prng_analysis/tests/test_stage4_miner_launch.py /home/michael/distributed_prng_analysis/docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff /home/michael/distributed_prng_analysis/docs/TODO_CONSOLIDATED.md
pgrep -af agents/watcher_agent.py
```

**Stop unless:** the first and last lines print nothing; the second prints `B`; the hashes are `2e5cf0e305bce125a2a6025e3e24258da9be2440a9902ab0da1aed201b0d6b0b` (`agents/watcher_agent.py`), `e86463d27baefdeb22dd8c9aaaabaa10cd3ca926d9de7bfda8a2473ba3894aa2` (`gate12_launch.sh`), `8026a691405995f5c8b0036df9733feaa97617ae8bbda80a7a9289a1cf15c15c` (`tests/test_stage4_miner_launch.py`), `132e65b8abee9eb0e011814fd766884b2209e6966638cea71f21fb17054eb5d9` (the recorded patch) and the to-do hash of main at `B` (the lead writes it: ________). Anything else: stop and tell the lead.

## 2. The landing tree is the one that was proved

```
W=/home/michael/tfm_worktrees/b129-round-a-land-20261224
(cd /home/michael/tfm_worktrees/b129-round-a-land-20261224 && sha256sum -c docs/drafts/b129_round_a_refit_s798a/landing_sha256.txt)
(cd /home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_land_20261224 && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_refit_s798a && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
bash /home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_refit_s798a/land_copy_round_a.sh --list
```

**Stop unless:** every line of the first check ends in `OK` (14 lines); the second and third each print `SUMS-OK`; the list ends with `files: <n>` equal to the number of lines of `landing_paths.txt` (132), and no `STOP` line. Read the list and its size before section 3.

## 3. Copy

```
bash /home/michael/tfm_worktrees/b129-round-a-land-20261224/docs/drafts/b129_round_a_refit_s798a/land_copy_round_a.sh --copy
```

**Stop unless** the last two lines are `size check: OK` and `sum check: OK (132 files)`.

## 4. Check the copy

```
(cd /home/michael/distributed_prng_analysis && sha256sum -c docs/drafts/b129_round_a_refit_s798a/landing_sha256.txt)
(cd /home/michael/distributed_prng_analysis/docs/drafts/b129_round_a_land_20261224 && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/distributed_prng_analysis/docs/drafts/b129_round_a_refit_s798a && sha256sum -c --quiet SHA256SUMS && echo SUMS-OK)
(cd /home/michael/distributed_prng_analysis && python3 scripts/todo_landing_check.py)
git -C /home/michael/distributed_prng_analysis status --porcelain
```

**Stop unless:** 14 lines `OK`; `SUMS-OK` twice; the landing check ends `todo landing check: pass against base HEAD` (a `NOTE ... C2 line ...` for row B129, which says "this commit", is expected); and `git status` shows exactly ` M` for `agents/watcher_agent.py`, `gate12_launch.sh`, `docs/TODO_CONSOLIDATED.md`, `tests/test_watcher_b109_loopback.py`, `tests/test_why_report_flags.py`, `tests/test_attack_s467a_b143_b144.py`, `tests/test_stage4_miner_launch.py`, `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff`, `docs/drafts/watcher_b109_20261210/attack5_s211a.py`, `docs/drafts/watcher_b109_20261210/attack6_s220a.py`, `docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py`, and `??` for `scripts/gate12_coordinator_witness.py`, `tests/test_gate12_b109_round_a.py`, `tests/test_watcher_b109_round_a.py`, `docs/drafts/b129_round_a_land_20261224/`, `docs/drafts/b129_round_a_refit_s798a/`. Nothing else.

## 5. Add, check the tree, commit, push

```
git -C /home/michael/distributed_prng_analysis add --pathspec-from-file=/home/michael/distributed_prng_analysis/docs/drafts/b129_round_a_refit_s798a/landing_paths.txt
git -C /home/michael/distributed_prng_analysis status --porcelain
git -C /home/michael/distributed_prng_analysis diff --cached --name-only | wc -l
git -C /home/michael/distributed_prng_analysis write-tree
```

**Stop unless:** `git add` printed no error (an ignored path is refused, not skipped); `git status` shows every path staged and nothing unstaged or untracked; the count equals the number of lines of `landing_paths.txt` (132); `write-tree` prints the `TREE=` of step 5 of the lead's list. Then:

```
git -C /home/michael/distributed_prng_analysis commit -m "B129 loop-back round A: WATCHER packages A-W and A-G, switch step1_loopback off; Gate 12 section 5 releases the fleet only on the witness script; the Stage 4 test and recorded patch follow the new launcher (A-S), hand-landed (attacks s721a, s731a, s756a; Beta X-B129-ROUND-A R1, no LIVE objection; READY r6 s798a; row B129, new rows B227 and B228; record docs/drafts/b129_round_a_land_20261224 and docs/drafts/b129_round_a_refit_s798a)"
git -C /home/michael/distributed_prng_analysis push origin main
git -C /home/michael/distributed_prng_analysis push public main
```

## The repository paths after the landing

| File | | Landing | sha256 | Lines |
|---|---|---|---|---|
| `agents/watcher_agent.py` | changed | **by hand only** (`owner_land.py:86`) | `6b97418a136ed2e1edd3dfefeb0f8845407945b52e39d41ede743988673899d9` | 6004 |
| `gate12_launch.sh` | changed | **by hand only** (`owner_land.py:86`) | `4e7b427e75bee4bcbba59c092ea5855b2eb82fbee97fcd917657c04b294e3e7a` | 550 |
| `scripts/gate12_coordinator_witness.py` | new | in the same commit | `a7ad4683b80fa229c8c39de7dca5a8c5fa921f341e0857e24d03d0330a4e1064` | 114 |
| `tests/test_gate12_b109_round_a.py` | new | in the same commit | `99e4d6efcdb6d605407cd2302034b2854ab21c65b486f7372e09db5519814cec` | 352 |
| `tests/test_watcher_b109_round_a.py` | new | in the same commit | `9ba6ba24dc50bacaa7a14d96233d4aa07a65d5b6d5b0e4ef43a58c707401b411` | 1455 |
| `tests/test_watcher_b109_loopback.py` | changed | in the same commit | `b2f4f71915412fadeb29db81f73f7646884df899ebce91dc5a705a3bed0ea52f` | 2452 |
| `tests/test_why_report_flags.py` | changed | in the same commit | `bee74017418c6fd8689f7c65d43fe135b17c1b9404af5bc9299af3753bae7c38` as delivered; `bee74017418c6fd8689f7c65d43fe135b17c1b9404af5bc9299af3753bae7c38` with the two strings (step 0) | 2215 |
| `tests/test_attack_s467a_b143_b144.py` | changed | in the same commit | `2d6aec889e992160c1cdda9dcfdf15b02e8fa6a16180be340ca6861c3024a021` | 250 |
| `tests/test_stage4_miner_launch.py` | changed (A-S) | in the same commit | `bc5d2e49518a1f6d8e8c7dd1ca112972f56c2fea74afa9cc2b68ee069d88d1c8` | 458 |
| `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff` | changed (A-S) | in the same commit | `a85325420a0a598103b547ad0b93e7b4461f0739d2158025b71b5da8866532e5` | 143 |
| `docs/drafts/watcher_b109_20261210/attack5_s211a.py` | changed | in the same commit | `856876b1f9a3f6f24a4917480a525bc18e808c81caabe8a4c8705fbbbebd7ec7` | 740 |
| `docs/drafts/watcher_b109_20261210/attack6_s220a.py` | changed | in the same commit | `823ee948b89cc474c02a5789afd17b9d7290af063841954edf6278ebfccdaf94` | 615 |
| `docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py` | changed | in the same commit | `94dff24be4c1169350fb8d37611d60452b99b85dbd51ebb1faa30f8a9491ed90` | 166 |
| `docs/TODO_CONSOLIDATED.md` | changed | in the same commit | `57eabdf195ffa02a156f1ab4c01817726f1579f983416f8d106a162b01b6659d` on `ebb6f68` only (changes with step 1 of the lead's list) | 1151 |

The files of each record folder are checked by that folder's own `SHA256SUMS`, which cannot list itself. The launcher (`gate12_launch.sh`) lands with the witness script in the same commit, and with A-S: the Stage 4 test pins the launcher's sum, so the launcher and that test must not land apart.

## After the landing (lead)

- Row B129's note and the top "Brought current" line say "this commit". Put the landing hash there in the next commit, or `scripts/todo_landing_check.py` fails (C2 for the row).
- Run `tests/test_s172_phase4_coordinator.py` on the landed commit (`PROOF_LIST_round_a.md` row 41). `tests/test_stage4_miner_launch.py` no longer waits for the landed commit (row 51).
- After the byte check, remove the landing tree, the proof clones and scratch named in the proof record, on every machine (proof routine item 5).
