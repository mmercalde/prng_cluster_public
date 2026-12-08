# todoJ: master to-do, PARKED counted separately (2026-12-08)

Task todoJ, documents only. Owner 2026-12-07 20:54-20:55, as given in the task brief: count PARKED separately.
No ruling file for those minutes was found in `logs/e2e_session/` (newest files are 2026-12-07, none mentions this),
so the owner's words are not quoted verbatim here. Base `6b7f2c3`. Files changed: `docs/TODO_CONSOLIDATED.md`
(section 1 table, the "Open:" line, one dated note, and a `[2026-12-08 todoJ: counted PARKED]` tag on each moved
row) and this file. Nothing committed, pushed or launched. No row was re-checked against code.

## Prior record

1. Searches run: `docs/TODO_CONSOLIDATED.md` section 1 (lines 385-417) by line range; row status cells by
   `/bin/grep -n -iE "parked|park |defer|until run 3|after run|after item|later run|research|not yet"` over sections
   0, 0b and 3; `docs/drafts/todo_recount_20261207/STATUS_A.md`, `STATUS_B.md`, `STATUS_C1.md`, `STATUS_C2.md` and
   `APPLY_REPORT.md` by grep, for the waits-on column each row was counted under;
   `ls logs/e2e_session/` in the main checkout for a 2026-12-07/08 ruling on PARKED.
2. Records found: section 1's "Recount 2026-12-07" paragraph and the todoI / evening notes (the last count:
   Open 298); `OWNER_RULING_owner_questions_batch1_20261207.txt` items 11, 14, 15, 16, 18, 19 (cited on the rows);
   `OWNER_RULING_next_work_20261126.txt:24-27` (build order item 5).
3. Labels: the PARKED column is `NEW` (asked for by the owner through this task). Every moved row is
   `ALREADY RECORDED`: its own text already says parked, deferred, or after a named later point. `CHANGES A
   RULING`: none.
4. Not searched: the host, ser8 archives, the private repository, project files not in the repository, the
   docs catalog, TB rulings, proposals, chapters, audits, BACKLOG, LEADS and `docs/exchange/` (a count change only,
   not a re-audit).

## Rows moved (10)

| Row | Section | Old column | Words that make it parked |
|---|---|---|---|
| "5 / after": Step 5 trees in parallel | 0 | NONE | position "5 / after" (owner build order item 5, after item 7, `OWNER_RULING_next_work_20261126.txt:24-27`); see also §3(d) Phase 3B, same item, owner 19:33 "after Run 3 and item 7" |
| "after the three Step 0-6 runs": Full code sync to the rigs | 0 | FLEET (STATUS_A :74) | owner 2026-12-03 18:37: "add it to the master todo list AFTER we run the 3 verstion of step-0-6" |
| B32 multi-trial switched Step 1 search | 0b (B) | NONE | "PARKED until Run 3 (owner 19:33 ... item 11 ...)"; "D1-D7 go back to the owner after Run 3" |
| B104 s103i selfplay plan | 0b (B) | NONE | "OPEN, after runs 1-2 and the rig code sync (owner's order 2026-12-04 07:01, section 0)"; the rig code sync is itself parked (row above) |
| Chapter 14 diagnostic-guided learning | 3 (a)-(c) [(b)] | REVIEW | "[RESEARCH, after item 7; owner 2026-11-29]"; "no work authorised"; item 7 is PARTLY (Lane 1 only) |
| Activate `draw_ingestion_daemon.py` on live draws | 3 (a)-(c) [(b)] | NONE | "ANSWERED (owner 19:33 ... item 15): not yet; after scraper 6-P2" |
| Phase 3B: parallel tree trials | 3 (d)-(e) [(d)] | REVIEW | "ANSWERED (owner 19:33 ... item 16): after Run 3 and item 7; measure first" |
| PRNG registry experiments (2 entries) | 3 (f) | NONE | "PARKED (owner 19:33 ... item 18)" |
| Digit-triplet frequency drift probe | 3 (f) | NONE | "PARKED as research (owner 19:33 ... item 19)" |
| Post-sweep analyses (4 entries) | 3 (f) | NONE | owner 19:33 batch1: "run once, on CPU, on Run 3 output" |

## Unsure (left where they are)

- §0 "— / after the Step 0-6 run" B-2 (/dev/shm/prng sharing): NOT BUILT, cites owner ruling
  `OWNER_RULING_b17_ramdisk_same_batch_20261202.txt`; runs 1 and 2 have run, so whether "the Step 0-6 run" is
  still ahead is not clear from the row. Kept NONE.
- §0 four "— / after the Step 0-6 run" rows from attacks s84x/s88x (Step 3 aggregate check, `_retry_on_localhost`,
  old Step 3 producers, Step 3 merge limits): position is "after", but the row cites an attack, not the owner.
  Kept where counted.
- §0 "Reds measured 2026-12-07": "Repair ... AFTER the Step 1 package lands"; no owner words in the row. Kept.
- §3(b) "vmap batching for selfplay (deferred until NN is stable)": deferral from TM S150, not marked as the
  owner's, and "NN is stable" is not a named point. Kept REVIEW.
- §3(b) "P1: connect attribution to discovery": "authorized only after P0"; a dependency, owner not named in the
  cell. Kept REVIEW.
- §3(b) Chapter 14 Phase 8 remainder, Phase 9, Phase 4, Phase 5 (TensorBoard, optional), task 3.6 (the
  "Chapter 14 extras"): no row text says parked, deferred or after a named point. Kept FLEET/NONE. If the owner
  means these by "Chapter 14 extras", they move on his word.
- B41: "which host or card runs selfplay (owner decides later)" covers one part only. Kept.
- §3(a) Brief I final acceptance "REVIEW (after Run 4)": Run 4 is past. Kept REVIEW.

## Totals

| | FLEET | OWNER | LEAD-REC | HAND | CLEANUP | REVIEW | NONE | PARKED | Open | DONE | SUPERSEDED | UNKNOWN | Rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before (`6b7f2c3`) | 24 | 0 | 0 | 16 | 69 | 61 | 128 | — | 298 | 94 | 3 | 11 | 406 |
| After | 23 | 0 | 0 | 16 | 69 | 59 | 121 | 10 | 288 | 94 | 3 | 11 | 406 |

Open + PARKED after = 298, equal to Open before.
