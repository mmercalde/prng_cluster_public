# M1 items 52 and 53: a pool sealed at or after its draw never counts (landing set, finisher, 2026-12-29)

**Lands ON.** `watcher_policies.json`, block `grade_draw_time`, `"mode": "on"` (owner 2026-12-28, 6:33 PM). It starts nothing on real draws: `loop_real_mode` is off and `configs/real_stream.json` does not exist.

**What TFM can do from this landing on.** Chapter 13 compares the durable seal time of each pool with the scheduled time of its draw. A pool sealed at or after that time gets `ERROR_NOT_FROZEN` and is no counted grade, the same in the loop and in grading by hand. That acts at once for whoever grades main's own ledger by hand. Practice and replay streams stay free by their own marker, whose sum stands in the record.

**The route to the real stream.** `make_loop_workspace.py create --real` lays `watcher_policies.json` and `configs/scraper_6p2.json` into the stream's own folder where they are absent; other bytes there, or a file or folder that cannot be read, are refused by name and nothing is copied. If the stream's folder is the source checkout itself, its own files are read and nothing is written.

**An unreadable file is not a missing one.** A failed look at a settings file or at the source folder is refused as `STREAM_SETTINGS_UNREADABLE`; only a name that is truly missing counts as absent. A read error at a marker or a ledger folder stops before the grader, writes nothing, and a later look grades.

**Files.** `chapter_13_diagnostics.py`, `pool_contract.py`, `scripts/make_loop_workspace.py`, `watcher_policies.json`, four test files and the new `tests/test_create_real_stream_settings_s950a.py`. `package_item52_53_on.diff` is the package Beta read in its third review, sha256 `3c839138ef0dc3fa737526e912aec3631480a549a9740e32eef3b01e47a4b04d`.

**Limits, stated:** those of the three requests `docs/exchange/to_beta/X-M1-SEAL-ON_R1` to `R3`. The ones to know first:
1. The stream's copy of `watcher_policies.json` is a copy. A later landing that changes that file makes a second `create --real` refuse (`STREAM_SETTINGS_DIFFER`) until a person has put the copy right; Beta suggests to compare the one block only. A later "off" on main does not reach a separate stream folder either.
2. A practice stream whose path runs through a link that a person made inside the workspace is not told as practice. No program of TFM makes such a link.
3. THEORETICAL: a marker taken away between the look and its opening counts as absent.
4. THEORETICAL (Beta R3, Q2): if the source checkout is moved away and back while `create --real` runs, the setup record can name both settings as absent although they are there. No file is written and no grade changes. Beta's suggested correction: equal names also have to pass `os.path.samefile`.
5. Older than this package (Beta R3, finding 2): a read error at the clone's `configs/real_stream.json` is reported as `REAL_DISABLED` (`scripts/stage_release.py:257-266`). Setup refuses and a retry is right; the word is wrong. To be corrected when that loader is touched (owner's principle, 2026-12-29, 7:10 AM).

**Who built and read it, all Claude:** s923a built the check, s926a attacked it, s938a and s941a read its rounds (Beta X-M1-ITEM52 R1 to R3); s950a wrote the switch-on and its route, s961a read it; s968a built the round after Beta R1, s969a read it; s984a the round after Beta R2, s985a read it; the lead laid in the readers' tried lines. Beta: X-M1-SEAL-ON R1, R2, R3, all on main. Beta's third review, 2026-12-29, 8:06 AM: no LIVE objection remains; Q1, Q3 and Q4 no objection, Q2 THEORETICAL (limit 4). It counted 26 refused cases with a right retry, 12 of them red on the form before, where the R3 request and s985a's page say 28 and 13.

The older pages here describe earlier forms, the first ones shipped off. Where they differ, this page and the R3 request hold.
