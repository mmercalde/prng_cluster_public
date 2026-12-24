# U4, the draw scraper's run program: proof record (finisher, 2026-12-24)

**Package:** `package_u4_land.diff` in this folder (sha256 `1309d23b66eb871bbcff802cf2c45d5cd1f9340f6a565f4e1705fb4044f286ca`), ten files, applied unchanged on main `d563a51`; the ten files have the sums that `landing_table.txt` of the set names. Between the set's base `1965846` and `d563a51` only documents landed. The to-do edit is the lead's script, run by the finisher: new row B230, a note on row B78, the hash of the last to-do landing in the top line.

**What it does:** `daily3_scraper.py` is rewritten in place. A dry run is the default; `--json` and `--recent`, which overwrote the draw file, are refused. **It is built in part: as shipped it fetches nothing and `--stage` is refused before any request.** The fetch transport is on main but not wired to it; the writer (U3's part, now the real `--stage` of M1 item 6), the page addresses, layouts and limits are missing. The unit and timer texts in `docs/scraper_6p2/` are not installed.

**Limits asked for by name** (all 30: `READY_U4_r7.md`, "Stated limits"):
- Limit 1: while another program holds the lock of the owner's notice file, a run that has a notice to write waits without a time limit and logs nothing. How long it may wait is the owner's (READY, owner point 11).
- Limit 27: a dry run that is fetching at the moment a release lands still compares the draws just released, and adds lines to its own dry-run records. This touches the owner's rule of 2026-12-21, "Stored draws are never rechecked against any site and never rewritten." No stored value, hand-over or candidate changes.
- Limit 30: its look for a running image takes the stage lock itself; the real `--stage` must bring its own look.
- Beta has not seen the fix of its one LIVE objection (Q1); a Claude agent that did not write it attacked it (`ATTACK_s742a.md`).

**Tests:** VM101, 2026-12-24, 11:28 to 11:40 AM, main `d563a51` with this package and the to-do edit, one file at a time, 8 GB cap, no GPU, `ssh` and `scp` refused: the 24 lines of `PROOF_LIST_U4.md`. 23 green, among them the 146 tests of `tests/test_scraper_u4.py`, which work only in folders they make themselves and refuse every network call. One red, `test_registry_ll_register`, with the same failure text on main without the package, run in the same hour. The chance red of limit 29 did not come up. The mutant tool was not run (it is not part of the gate).
