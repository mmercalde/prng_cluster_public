# Step 1's rows: numbers that go on, session sets that occur, and no unreadable study taken for a missing one (landing set, finisher, 2026-12-29)

**No switch.** It acts in every new Step 1 run from the landing on, on real draws too. The part in `utils/sequence_alignment.py` acts only in a practice workspace with the alignment on. It starts nothing by itself.

**What TFM can do from this landing on.**
1. A run that adds to a published generation numbers its rows above that generation's highest number. Launches chained into one generation had 1, 1, 1, 2 and have 1, 2, 3, 4 now. A generation whose rows cannot be read stops Step 1 before its first trial.
2. Step 3 tells two runs apart by number and window together, and keeps for each survivor only the published trials whose skip range, skip mode and seed range hold it. What this does not tell apart is refused by name.
3. The search draws only session sets whose sessions all occur in the dataset. A dataset with both sessions offers what it offered before, in the same order.
4. A study that was searched under other session sets is refused, or passed over in an automatic choice, before anything of it is written.
5. A study that is there and cannot be read is never replaced by another or by a new one: the run stops before its first trial and names the study and the cause. A study that is truly absent, or holds no study of that name, is treated as before.

**Files.** `window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, `utils/sequence_alignment.py`, `utils/step1_sampler.py` and eight test files, three of them new. `package_step1_rows.diff`, sha256 `0e12a3e67ddee2691a27a99e8560705b39ee9e9530d722ae7f9fed6df131663e`, is the package Beta read in its fourth review (`687041e66c77a32e`) with the one correction Beta asked for there and its test, nothing else.

**Beta has not read that correction before the landing.** By the owner's word (2026-12-29, 11:46 AM) there is no fifth review: a second agent, s994a, checked it, and Beta looks at the landed lines. It is one expression in `utils/step1_sampler.py`: the refusal shows the error that was really met, no longer one that Python had set aside on purpose.

**`tests/test_discovery_boundary.py`** was read by Beta in the fourth review, by the owner's word (2026-12-29, 10:08 AM). It holds the Step 1 programs line for line against an old commit and a list of the places that later landings changed. The package's places were not in that list, so the file was red with the package and green on main. The finisher wrote them in, held by the sum of their lines; no program line changes.

**Limits, stated** (those of the three requests `docs/exchange/to_beta/X-M1-STEP1-ROWS_R1` to `R4`):
1. A study store that is damaged for good stops every automatic choice until a person moves it away; a named resume of another study and a fresh start are not touched. WATCHER never chooses automatically.
2. After a refusal WATCHER stops with a notice and does not try again by itself (`agents/watcher_agent.py:2157-2184`); a lock of a moment needs a new start by a person.
3. Partition workers (`n_parallel` above 1; it is 1 by ruling) number their rows from 1, without the floor, as before; nor are their existing stores asked for the session sets (Beta R1, finding 4). A damaged study there can still count as one that does not exist (Beta R3, Q3; kept open by the owner, 2026-12-29, 10:12 AM).
4. Two runs that start at once read the same floor and share numbers; Step 3 tells them apart by number and window.
5. Step 2 counts a shared number once (`scorer_trial_worker.py:488-491`), as before.
6. A one-session study opened before this landing is not continued on a one-session dataset; the way on is a fresh study.
7. A checkpoint made before B160 still gets its `resume_provenance.json` before the refusal, as before.
8. One published entry that contradicts its own rows is not caught (Beta R1, finding 5).
9. Cost: the floor reads the whole archive for its sum, and the session question builds a list of every earlier trial also where the tag already matches (Beta R2, finding 5: two early returns).
10. An entry that vanishes or cannot be looked at while the study files are sorted by age stops the run with the system error, as before; no study is opened. A folder that carries the name of a study is refused with the words of the driver, "disk I/O error".

No persistent worker, no rig, no card and no search of real size has run with it.

**Who built and read it, all Claude:** s935a built it, s940a attacked it, s947a made the fix round, s948a read it (Beta R1); s956a built the round after R1, s966a read it (Beta R2); the lead wrote the round after R2, s988a read it and tried two of its corrections, which are in (Beta R3); the lead wrote the round after R3 (one reading of the folder, the real cause in the refusal; owner 2026-12-29, 10:12 AM), s989a read the test list and s992a the round; the lead laid in Beta's correction after R4 (owner, 11:46 AM), s994a checked it. Beta's fourth review (`docs/exchange/from_beta/X-M1-STEP1-ROWS_R4_BETA_REVIEW.md`): Q2 LIVE, closed by the correction named above; Q1 THEORETICAL, with several workers only, kept in the backlog; Q3, the test list, no objection.

The older pages here describe earlier forms. Where they differ, this page and the R4 request hold.
