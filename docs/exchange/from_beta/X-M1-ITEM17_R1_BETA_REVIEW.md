## Prior record

**Finding 1 — ALREADY RECORDED, missing from the request's governing record.** The delegated ruling for items 16 and 17 in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at RF:5593–5600 says the loop must not open the draw file before release, specifies the pointer and ledger link, and assigns cleanup at source to item 5. It mentions one marked test. This package has two covering that dependency. RF:5626 also settles strict notice display. The item 5 landing record explicitly carries its Q4 into 16/17 (`docs/drafts/m1_item5_landing_set_20261224/PROOF_RECORD.md:14–18`, `docs/exchange/from_beta/X-M1-ITEM5_R1_BETA_REVIEW.md:56–64`). The distinction between release and the row frontier remains open for integration.

- I reran the request's ten expressions with `git grep -l -E` and per-file matching at `d563a51` and the review base over `docs/{PROJECT_FILE_CATALOG.md,TB_RULING_*,PROPOSAL_*,CHAPTER_*,*_AUDIT.md,TODO_CONSOLIDATED.md,BACKLOG.md,LEADS.md,exchange/}`. Counts in request order agreed at both revisions (0, 0, 0, 0, 0, 6, 2, 6, 7, 50). `git log 231006a..HEAD --` on the five files and the writer found only `36c0a3b` on the writer.
- I searched wider `docs/`, the supplied records and local owner rulings with `rg` and `git grep` for item 17, 16/17, B140, staged names, notice display, release status, pending roots, mixed manifest hashes, linked metadata, workspace refusals, stray children and nested replay context. I read `CLAUDE.md:43–72` on the learning loop and checked the v1.4a execution handoff at lines 65 and 109–113. No withdrawn declared-test requirement surfaced in the patch.
- **ALREADY RECORDED** — RF:575–576,597–599, `docs/TODO_CONSOLIDATED.md:443,504,519,527,560` (B140, B201, B222, B226, C25), REV9 §§5.2, 5.5, 5.8.1, 8, 9.4 and gate at line 2757, READY lines 57–83,106–156,261–279, and the two attack tables at l068a:28–40 and l079a:27–34. Q8 below treats those as status.
- **NEW** — the mixed pointer digest, marker echoes, replay context read, linked inputs and correction to limit 9 below. **CHANGES A RULING** — none.
- **Not searched** — live data, ledgers, run state, other hosts, private archives, remotes, or project files outside the supplied material and local records above. The separate landing draft `READY_i17_limits.md`, attack probe sources and raw outputs were **UNAVAILABLE** in the review set. I assessed the changes described in the request.

## X-M1-ITEM17 · R1 · 2026-12-24 · Before commit

Main and review clone `~/tfm_worktrees/i17-beta-r1-s779a-20261224` both at `4128f4ff68dca2a3605b6c1185b99bd9288fb284`. Initial `git status --porcelain` on main

```text
?? docs/exchange/to_beta/X-M1-ITEM17_R1_ALPHA_REVIEW_REQUEST_release_status.md
```

Initial review clone status

```text
 M agents/watcher_loop.py
 M tests/test_dataset_release.py
 M utils/dataset_release.py
?? docs/drafts/m1_item17_beta_r1_20261224/
?? tests/test_b140_loop_staged_name.py
?? tests/test_release_status.py
```

All code references below use the review clone unless marked base. L = `agents/watcher_loop.py`, R = `utils/dataset_release.py`, S = `scripts/stage_release.py`, B = `tests/test_b140_loop_staged_name.py`, T = `tests/test_release_status.py`, D = `tests/test_dataset_release.py`. Under `docs/drafts/m1_item17_beta_r1_20261224/`, REV9 is `governing/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md`, READY is `i17/READY_l077a.md`, and l068a and l079a are the respective `attack/ATTACK_*.md` files.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1. Release and output | OBJECTION | THEORETICAL — Printing a staged pointer digest required a mismatched context that the normal pin did not produce. |
| Q2. One release decision | NO OBJECTION | — |
| Q3. Message sites | OBJECTION | THEORETICAL — Three early refusals printed a version filename supplied in a malformed marker. |
| Q4. Field names and writer | NO OBJECTION | — |
| Q5. Rule 2b | NO OBJECTION | — |
| Q6. Replay | OBJECTION | THEORETICAL — A stray process plus a 2,000-level context changed a replay refusal into an uncaught exception. |
| Q7. Test claims | SUGGESTION | — |
| Q8. Open findings | SUGGESTION | — |

**No LIVE objection to this package.** The repaired bootstrap no longer stops reads in the test stream. Real mode still refuses at L:285–286. The evidence here concerns release decisions and output only.

### Q1. One mixed field can expose a previously withheld pointer digest

I found no false release in the tested REV9 rule 2/2b combinations. R:523–562,565–598 gives withdrawal priority, then the pointer, then a qualifying record, then pending or absent. A main root by itself grants nothing. The query returns fixed words (R:178–187,565–598). It trusts the record's declaration. Verifying the bootstrap's exact bytes and count or a root's approval belongs to the writer and verifier (REV9:2582–2589,2603–2606,2616–2624). Limit 8 applies.

**Reproduced on the B140 refusal.** Using B:86–107,116–131,145–182,259–275, leave A current, stage B and record C as released. Note B and its candidate pointer hash with `note_block`. Freeze A against C's dataset block with only `manifest_sha256` replaced by B's pointer hash. I confirmed the hash was withheld before the call. The entire hash appeared in both `SNAPSHOT_CHANGED.detail` and stdout and was gone from the withheld set. REV9:2064–2069,2757 counts it as a name. This exceeds the short or previously unseen digest limits.

L:1360–1367 notes the block before comparing. L:552–569 removes every accompanying digest when C is released. L:614–620 checks the path and predecessor and prints the entire block without establishing which manifest that hash identifies. Normal pin takes the fields together (L:1679–1688). I did not observe it creating this mismatch. Avoid clearing a previously withheld pointer hash solely on a dataset claim. When the manifest association is uncertain, use the existing field-difference message at L:621–622. Add the mixed field to B:271–275.

### Q2. Compare the same digest and the same inputs

Both calls use R:565–575 (R:598,753–769). I tested current and candidate digests against every ordered sequence of zero, one or two of ten forms — releasing, released, both bootstraps, pending, withdrawn and four root combinations. All 222 status answers and 666 role comparisons agreed with the expected classification. I counted only `admitted_as="released"` as released. Candidate and old-key admissions are distinct (R:771–796).

The file check also enforces path, filename, current bytes and row checks (R:678–750). Separate calls can observe different snapshots. The recorded item 5 Q4 still applies because a released admission returns at R:763–769 before the ordinary-file frontier comparison at R:784–789. Agreement does not settle that separate content question.

### Q3. Three sites in the group of 50 can echo a name

I counted 65 sites, split 15 and 50 (B:559–617,622–654). Using the actual marker loader and `main_entry`, I put the synthetic candidate filename in turn in a bad mode, a mismatching workspace path and an invalid execution-set object. Each printed the filename and returned 2. The last two had a replay marker that failed validation. The bad mode alone demonstrates the non-replay case.

L:285–289,305–310 interpolates those fields. Assignment at L:2317 never completes, so L:2309,2336–2338 passes `None` to the bypass at L:588–589. B:317 expressly expects that bypass. These are inherited echoes before a valid workspace exists. Restrict the table's claim to well-formed marker values or use fixed diagnostics for invalid fields. I found no ordinary marker producer putting a version there. For the 15 sites see Q1. The intended two refusals with coherent data passed B:198–215,244–275,319–333.

### Q4 and Q5. Writer compatibility and role boundaries

READY:106–122 is compatible with REV9:1181–1189,2603–2606,2616–2624. The field `kind`, the word `intent`, the omitted phases and the count field's spelling are local choices. R:523–558 does not check the count. S:126,763–781 writes ordinary v1 lines without `kind` on either side of the pointer move. S:424–434,717–722 copies the last matching line if no released phase exists. The bootstrap copy works. D1 below still matters for other kinds.

REV9:1249–1252 expressly binds both privileged roles to 2b. R:758–778 refuses withdrawal and an as-yet unreleased pending root before the candidate exception. A later valid release clears the pending restriction. Withdrawal persists (REV9:1939–1943). The post-backlog grade dependency at REV9:2434–2437,2529–2533 and l068a:86–89 remains unresolved for item 6. Limit 7 correctly describes the refusal. Its suggestion about how item 6 reads the bytes does not itself authorize an exception for the grader.

### Q6. Replay does an extra read

I compared base L:691–694 with L:799–806 through the B:145–173 harness using a stubbed stray-process scan, no child, and a replay workspace. With ordinary context, both returned the same `CHILD_UNKNOWN` text and code 2. Base read context zero times, package once. With `context.json` containing 2,000 nested empty arrays, base still returned 2 and the package raised `RecursionError` after writing the refusal record. L:198–206 does not catch it. The release query was never called in either case.

This path precedes the normal context read (L:1409–1410,2055–2060,2152–2161). Put the context lookup and note inside `if not is_replay(ws)`. B:299–317 covers the two replay messages and B:337–355 exercises a non-replay stray. The reported comparisons at l079a:84–89 are consistent with my ordinary case.

### Q7. What the tests establish

- B:622–670 compares function, code or call, multiplicity, six added examples and the two output wrappers. It cannot prove the contents of unchanged sites. B:378–395 samples hex forms at the configured threshold. Its name overstates coverage of encodings. B:469–503 changes the temporary file at the call to the real loader, checks three errors, traceback and context, and checks replay exceptions.
- I invoked B:517–544 without expected-failure handling. Both failed on the synthetic filename, one in the freeze log and one in the traceback. The second accepts any exception and leaves `text` unset on normal return. Assert the intended failure explicitly so an unrelated failure cannot stand in for the known one.
- T:67–125,127–211,213–249 checks reasons, opening paths, precedence, damage and bad inputs. D:1582–1628 actually runs the practice stage, checks the copied line except the value of its timestamp, retries with a duplicate and tests withdrawal. D:1630–1717 covers placements, pointer handoff, copies, roles and malformed kinds. See finding 2 for the open-path assertion's limit.

### Q8. Disposition of each open item

| Item | Recommendation for this landing |
|---|---|
| D1, D8 | State both. Specify root intent before the ordinary releasing line on main placement, including backlog (REV9:2434–2437). If a root instead comes last before a crash after the move, S:717–722 adds a phase rejected at R:536–544. Keep the proposed kindless releasing-line selection with item 6. Real writes remain disabled (S:301–306). |
| D2 | Carry the command, streamed output and error logging into real-mode integration (`agents/watcher_agent.py:3186,3196–3204,3867–3873`, `prediction_generator.py:1395–1402,2010`). **The notice record may retain both fields** in `predictions/` (REV9:2069–2070, `pool_contract.py:526,543–545`, S:124,193). Display and backed-up output must hide them (RF:5626, REV9:2065–2068,2757). |
| D3, D7 | Correct READY:102–104 and state the display collisions. Both readback reasons exist (L:2002,2018). L:1574–1575 writes the record before L:1266 filters display. I did not remeasure the probabilities. |
| D4 | State all four as test gaps in limit 18. Add the timestamp suffix, another exception class, bad intent placement and look-alike schema/digest keys to existing cases when touched (l079a:129,133,143,146). |
| D5, D6, N2 | State alternative encodings and both stale-cache directions (L:547–562,597–604). Normal withdrawal concerns a waiting candidate (REV9:1939–1943). Q1 is a separate case. |
| G4 | Accept the missing general size filter as a limit. Keep checking actual messages for size (B:191–215, REV9:2064,2757). |
| G7, G8 | Accept both. Remove each mark with its source fix and qualify the inventory as a count (Q7). |
| N3, N4, N5 | Accept pointer trust, loss of folder detail and the misspelt-key limit (R:242–250,527–531,559–560,585–598, L:1641–1645). A foreign spelling outside the normalization can leave a plain released line. |

## Additional findings

1. The missing governing record is first under Prior record.
2. **THEORETICAL — The two metadata paths can lead to version bytes.** In separate temporary streams I linked the current pointer or release record to the staged version. T:27–43 observed the candidate file opened in both cases. Both returned unknown on these fixtures. The subset check at T:70–71 still passed because it resolves the allowed names through the same links. R:278–308,366,475–486,589–594 follows those links. The claim at R:4–6,579–583 therefore assumes isolated metadata. I found no such layout in the supplied fixtures. Reuse the isolation principle at S:212–222 when connecting real mode under RF:5594. Test the actual target independently of the two allowed path spellings.
3. **Limit 9 needs correction.** With no `predictions/` directory I got `released / CURRENT_POINTER`. R:475–482 treats a missing record as empty, as REV9:1194–1195 requires. L:540–544 uses the watched pointer's directory. A missing current pointer or unreadable existing record gives unknown. A missing record alone leaves pointer authority intact. Keep that distinction in the handoff.

## Verification

The request SHA-256 was `5aaf245fb974b39c0ea802e1a5ff86b5de2e7e8aae7341232a555ecee3d5b0b7`. All three before hashes, five after hashes and nine record hashes matched the request at lines 76–94. Forward and reverse `git apply --check` passed on main and the package respectively.

After `source ~/venvs/torch/bin/activate` I ran each test file separately with `python -B` from a temporary directory, using the clone on the import path. T passed 13, D passed 46 and B passed 26 with 2 expected failures. I ran the synthetic comparisons above. I read the writer, output paths and attack records. I did not rerun the full landing suites, mutation campaigns or replay corpus. No real stream, pipeline, worker or host was used.
