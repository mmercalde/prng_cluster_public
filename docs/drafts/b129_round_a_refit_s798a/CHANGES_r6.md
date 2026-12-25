# READY r6: what changed from r5 (s798a, 2026-12-24)

Every sentence of `docs/drafts/b129_round_a_land_20261224/READY_round_a_r5.md` that r6 changes, old and new, word for word. Two sections are new in r6: "Open for the lead (s798a)" and "What changed from r5". Nothing else changed.

## 1. Prior record

**Old:**

> (r5's section, at 6f70b93)

**New:**

> (s798a's section, at ebb6f68; above)

## 2. title

**Old:**

> # Loop-back round A: READY r5 (s749a's r4, corrected from s756a's attack by s760a, 2026-12-24; documents only, no line of the package changed)

**New:**

> # Loop-back round A: READY r6 (s760a's r5, refitted behind M1 items 25, 7, 45 and 17 by s798a, 2026-12-24; documents only, no added or removed line of round A changed)

## 3. base line

**Old:**

> Base: 6f70b93c201bb898f055499b6dd2f2122d0befb3 (main, which holds B119). base 6f70b93, main 6f70b93 (the worktree's HEAD; main itself was not read).

**New:**

> Base: ebb6f688efc8799fb95d4d133ac5dfed2c719c78, then items 25, 7, 45 and 17 in this order: `package_i25_on_item20.diff`, `package_i7_on_item25.diff`, `package_i45_land.diff`, `package_lw45.diff`, `package_i17_land.diff` (s798a's inputs). base ebb6f68, main ebb6f68 (the worktree's HEAD; main itself was not read). The landing's real base is main after item 17; the lead writes its sha in `HAND_LANDING.md`.

## 4. apply sentence

**Old:**

> On `6f70b93`, A-G then A-W apply with no offset and no fuzz, and the other order gives the same tree; the 11 files equal byte for byte the 11 files s749a recorded and s756a tested (s749a's `apply_checks.txt`; s760a's check is `APPLY_CHECK.txt` in this folder). The hand-landed diff gives the same two files.

**New:**

> On that base the s749a diffs do not apply: item 45 put two methods (`_safety_ok`, `_write_shared_halt`) right after `_loopback_refuse_start`, and its list `B97_HUNKS` right after `B143_B144_HUNKS`, so one hunk of `agents/watcher_agent.py` and one of `tests/test_why_report_flags.py` lost their context. s798a refitted those two hunks: `package_A-W_s798a.diff`, `package_A-G_s798a.diff` and `hand_landed_s798a.diff` hold the same added and removed lines, in the same order, as s749a's (`PLUS_MINUS_PROOF.txt`, sha256 of both lists); A-G then A-W apply with no offset and no fuzz, the other order gives the same tree, and the hand diff gives the same two files (`APPLY_CHECK_s798a.txt`). Eight of the 11 files equal s749a's byte for byte; `agents/watcher_agent.py`, `gate12_launch.sh`, `tests/test_watcher_b109_loopback.py` and `tests/test_why_report_flags.py` differ by item 45's lines only. Package A-S (new) brings `tests/test_stage4_miner_launch.py` and the recorded Stage 4 patch to round A's launcher (`STAGE4_CHECK.txt`).

## 5. memory line

**Old:**

> STOPPED-MEMORY: none in s749a, s756a or s760a.

**New:**

> STOPPED-MEMORY: none in s749a, s756a, s760a or s798a.

## 6. scratch line

**Old:**

> Proof and scratch folders: none left by s749a (`/tmp/s749a.kUH8`), s756a (`/tmp/s756a.dBsi`) or s760a (its `git archive` trees under `/tmp`, removed at the end). The landing proof's folders are named in `HAND_LANDING.md` in this folder.

**New:**

> Proof and scratch folders: none left by s749a (`/tmp/s749a.kUH8`), s756a (`/tmp/s756a.dBsi`), s760a (its `git archive` trees under `/tmp`, removed at the end) or s798a (`/tmp/s798a.ji6T`, removed at the end). The landing proof's folders are named in `HAND_LANDING.md` in this folder.

## 7. files table

**Old:**

> | `package_A-W_s749a.diff` | whole WATCHER package; on `6f70b93` it applies as it is |
> | `package_A-G_s749a.diff` | whole Gate 12 package; the same bytes as `package_A-G_s727a.diff` |
> | `hand_landed_s749a.diff` | `agents/watcher_agent.py` and `gate12_launch.sh` |

**New:**

> | `package_A-W_s798a.diff` | whole WATCHER package; s749a's lines, two hunks refitted (context only) |
> | `package_A-G_s798a.diff` | whole Gate 12 package; s749a's lines, its hunk headers renumbered (they applied with offset 14) |
> | `hand_landed_s798a.diff` | `agents/watcher_agent.py` and `gate12_launch.sh`; the watcher hunk refitted as in A-W |
> | `package_A-S_s798a.diff` | new: `BASE_SHA256` and two texts in `tests/test_stage4_miner_launch.py`; hunk 4's header in `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff` |
> | s749a's three diffs | stay, by path, in `docs/drafts/b129_round_a_land_20261224/` |

## 8. landing of the files

**Old:**

> B119 is on main, so B119's four diffs are no longer applied first. The launcher is landed with or after the witness script; `HAND_LANDING.md` lands all 11 files in one hand commit.

**New:**

> B119 is on main, so B119's four diffs are no longer applied first. The launcher is landed with or after the witness script, and with A-S (the Stage 4 test pins its sum); `HAND_LANDING.md` lands all 13 files in one hand commit.

## 9. line citations

**Old:**

> Lines are `agents/watcher_agent.py` with the package applied, read again on `6f70b93` by s760a where they are cited below;

**New:**

> Lines are `agents/watcher_agent.py` with the package applied, read again on `6f70b93` by s760a where they are cited below (on the refit tree they move: for example `:4612` is `:4663`, `:4661-4662` is `:4712-4713`, `:5289` is `:5340`, `:5824` is `:5895`; s798a, by matching each cited line);

## 10. tests

**Old:**

> As s749a and s756a ran them, one test process at a time:

**New:**

> As s749a and s756a ran them, one test process at a time, on their trees. **Not rerun on the refit tree** (s798a runs no test); `tests/test_why_report_flags.py` is expected red there in `test_argv_builders_unchanged` until the two strings are decided ("Open for the lead"):

## 11. L21 cause

**Old:**

> Cause, by reading: the check at the top of the loop (`:4609-4615`) gives the request the pending marker only `if not step_started` (`:4612`),

**New:**

> Cause, by reading: the check at the top of the loop (`:4609-4615`; `:4660-4666` on the refit tree, where item 45 made the check `self._safety_ok()`) gives the request the pending marker only `if not step_started` (`:4612`; `:4663` there),

## 12. owner list 1

**Old:**

> 1. L21: on main, needs no switch. A new to-do row (number left to the lead).

**New:**

> 1. L21: on main, needs no switch. Row B227.

## 13. landing

**Old:**

> Ready with the switch off, after this text. Landing record: this folder, `docs/drafts/b129_round_a_land_20261224/` (made by s760a; commands in `HAND_LANDING.md`, proof list in `PROOF_LIST_round_a.md`).

**New:**

> Ready with the switch off after the lead's decision on the two strings ("Open for the lead") and the to-do edit remade on main after item 17. Landing record: s760a's folder `docs/drafts/b129_round_a_land_20261224/` as it is, and this folder, `docs/drafts/b129_round_a_refit_s798a/` (commands in `HAND_LANDING.md`, proof list in `PROOF_LIST_round_a.md`, both here).

## 14. Beta line

**Old:**

> Beta has not seen fix round 2 or s756a's attack.

**New:**

> Beta has not seen fix round 2, s756a's attack or this refit. What in Beta's review rested on the old launcher and WATCHER bytes: `REPORT_s798a.md`, section 6.

