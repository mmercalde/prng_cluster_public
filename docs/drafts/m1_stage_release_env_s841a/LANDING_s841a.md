## Prior record

Searches (s844a, worktree at `e08f9ba`): `ls docs/drafts | grep -i s841a` (none before this one); row B234 of `docs/TODO_CONSOLIDATED.md`; `scripts/owner_land.py:86-87`; `scripts/todo_landing_check.py` rules C1 to C6; `READY_B179.md`. The fault and the package: ALREADY RECORDED (`READY_s841a.md`, whose searches I did not repeat). The place of the to-do edit: NEW. CHANGES A RULING: none. Not searched: the hosts, `logs/`, the private repository.

# To land: importing the stage tool no longer takes the card away from the steps (s844a, 2026-12-25)

Base: e08f9ba644ac26539ce91c08cf7dad38e92a5394, with item 6 on it.
Proof and scratch folders: none left.
Status: built by s841a. Attack s843a: BREAK 0, GAP 1, NIT 1, ready to land yes; the practice learner has no test of its own (GAP-1). Beta: Q8 of X-M1-ITEM16 R1. The landing proof has not run.

**What TFM can do with it that it could not before.** A retrain that WATCHER starts in a practice workspace, and the practice run itself, give their steps the card setting they were started with. Before, a setting that was not set reached every step as "no card". No real step has run with it yet; the next practice run shows whether the training uses the card.

**No switch: it acts from the landing on.** A practice workspace holds its own copy of the programs, so one made before the landing keeps the old line. Make a new one.

**Order: right behind item 6.** Without item 6 the package does not apply. It also applies behind items 6, 18 and 16.

**By hand: no file.** Neither `scripts/stage_release.py` nor `tests/test_stage_release_k3.py` is on the hand-landed list (`scripts/owner_land.py:86-87`), so the owner lands it the ordinary way with `scripts/owner_land.py`. By hand are only the marks and the to-do line:

1. Put the attack in `records/ATTACK_s843a.md` and its first line above; remake `SHA256SUMS`.
2. **Item 6's own to-do edit does not apply on `e08f9ba`:** its first two hunks (the top line, row B181) were cut before items 50 and 54 landed; only row B226 fits. Remake it when item 6 lands. That landing must also put `e08f9ba` in place of "this commit" in row B234, or the to-do check stops it (rule C2).
3. Then use `todo_edit_hash_filled.diff`. If row B234 still says "this commit", use `todo_edit.diff`. Both give the same row: one sentence more, no new row.
4. Fill in `@DATE@` (the landing day) and `@HASH@` (the main commit it lands on), once each.
5. Run `PROOF_LIST_s841a.md`, the needed-first files first.

**Known red:** control KX0 of `tests/test_stage_release_k3.py`, red on main too. It loads an old `pool_contract` that has no `key_grade_lines` (`docs/drafts/b179_gemini_r1_20261223/READY_B179.md:92`).

Nothing here measures hit rate.
