## Prior record

Searches, in this worktree at `ebb6f68`. Q = `X-M1-ITEM17|M1-ITEM17|ITEM17|withheld_beside|withheld_digests|note_version|snapshot_changed_text|shown_text`.
- `grep -lE Q docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`: no hit.
- `grep -rlE Q docs/exchange docs/drafts`: the four files of Beta's round R1 (names only; I did not open them).
- `grep -nE "B140|B201|B222|B226" docs/TODO_CONSOLIDATED.md`: rows at 445, 506, 521, 529.
- Read: the delta, REPORT and READY of s796a, and the attack s791a. Of the whole package diff, only the parts of `agents/watcher_loop.py` and `utils/dataset_release.py` named here.

| Item | Label |
|---|---|
| E1, E2, E4, E5, limits 11, 19, 20, 22 | ALREADY RECORDED: ATTACK_s791a.md, READY_i17_s796a.md |
| G1, G2, N1, N2 below | NEW (N1 is the case limit 19 describes) |
| Changes a ruling | none |

Not searched: `logs/`, other machines, archives, the private repository, REV9.

# READ s800a: item 17, the last read

**BREAK 0, GAP 2, NIT 4. Ready to land: yes.** No finding asks for a code change. G1 needs a crafted text, and N1 needs damaged records in a workspace that is not a replay, which the loop refuses today. Nothing here measures hit rate.

Inputs: `sha256sum -c` clean. The package applies to my HEAD and gives the READY's five sums. Its base is `e221909`; since then main changed only `agent_manifests/prediction.json`, `tests/test_b35_step2_pin_default.py` and documents, none of them in the package.

## Findings

| # | Class | What happens | Smallest answer |
|---|---|---|---|
| G1 | GAP, wording; the pattern is not in this round's difference | A staged name glued directly behind another name's dash or digits is not seen as a name. `<id><id>` prints `staged-20400103T...Zily3-20400103T...Z-657d69610bd8`: the front is lost, the 12 digits stay. It happens when that version's sum was not noted, and always before a workspace exists. Cause: the first match also takes the `da` of `daily3` as hex digits (`agents/watcher_loop.py:529`). I found no message that glues names. | Add the case to limit 20 and to "What item 16 can rely on" 3 |
| G2 | GAP, tests | Four of my six faults are not caught (point 6). The code is right in all four. | State, or add when touched |
| N1 | NIT | With **two** staged versions a held sum can come out. A damaged block pairs D's pointer sum with B's exact name and sum; B is released; the same block is noted again. D's sum is then printed. Limit 19 says exactly this. Limit 11's "stays hidden until the process ends" is too absolute for it. | In limit 11: "or until that other pair is found released" |
| N2 | NIT | "E1 and E4 cannot both hold" is true for what the loop notes, not in general (point 4). | One word in limit 11 |
| N3 | NIT | The test's comment points to `docs/drafts/m1_item17_last_s796a/READY_i17_s796a.md`. | Land the READY at that path |
| N4 | NIT | The READY's line numbers in `docs/TODO_CONSOLIDATED.md` are two too low on today's main. | None needed |

## The seven points

**1. The difference.** Every changed code line serves E1 or E2. The test changes serve E1, E2 and E5. The list of marks that may touch a name goes beyond E2's own words, but without it ordinary messages would lose released names. The rest is comments.

**2. E1 holds with one staged version: no held sum was printed.**
- The attack's 243 blocks as pairs: 52,488 cases. In 13,608 the sum was held just before; none printed it. I did not run its longer orders again.
- My own three in a row (name or sum right, wrong, missing, odd or in capitals), with B never released, or released before the second or third block: 219,024 blocks. No held sum was printed, and no later line would show one.
- With a second staged version D: 79,092 blocks, 126 printed a held sum, all D's (N1).
- Control: the same probe on s788a prints held sums in all three parts, so it can see the fault.
- Sums that were never held are still printed, as limit 19 says.

**3. E2 and the whole name.** After a real release I raised these messages and compared them with main's text:

| Message (line in `agents/watcher_loop.py`) | Name still whole |
|---|---|
| `STREAM_OUTSIDE_WORKSPACE` (1673) | yes |
| `DATASET_UNREADABLE` (1684): no permission, file gone, a folder, wrong shape | yes; for broken or too deep JSON the error itself holds no name |
| `SNAPSHOT_CHANGED` (1396) | yes, main's text |
| `CHILD_UNKNOWN` (834): path after a blank or `=`, two paths, JSON argument | yes |
| `_approval_refusal` (2211): name as a value | yes |

- The other sites that can hold a name (472, 489, 504, 1220, 1224, 1321, 1342, 2178) I read only. They put it in quotes, after `/`, or before a blank or colon. The gate's wrapped errors can hold any text.
- **Ordinary messages that lose a released name: 0.** Made-up command lines that lose it: names joined by `,` or `:` without a path, `name.log`, `name.tmp`, a folder named by the id, a name in `{}` or `<`, a full stop behind, an escaped quote. Limit 22 covers all of them.
- **Crafted:** 12,297 characters in front, behind and on both sides, 147,564 texts. The whole staged name was never printed. Its 12 digits were printed in 22 texts, all G1.

**4. E4.** The builder is right about the facts the loop notes: a claim in a block cannot tell the two cases apart. One simple rule keeps both, in words only:

> A pointer sum belongs to a version only if the loop has itself hashed a pointer file with that sum and that file names that version. Such a proof clears the damaged pairs. A claim in a context block never does.

The loop already hashes such files: the watched pointer in `pin` (1632-1637) and the cycle's snapshot in `_freeze` (1391). It works only while a pointer file of that version is still there. I have not tested it. It need not hold up the landing: what E4 costs is a shorter text in a process that is about to end.

**5. Replay equals main: yes.** 46 cases through the real `main_entry`, 40 before the ordinary runs, most of them refusals. Compared: text, exit code or error, 824 files and 1,808 file events. 44 are the same. The two that differ are the damaged markers holding a name, as limit 20 says. `SNAPSHOT_CHANGED` (four ways) and `CHILD_STILL_RUNNING`, which the attack did not reach, are the same as on main.

**6. Six faults in the changed lines: 2 caught.** Each was shown to change behaviour.

| Fault | Caught | Effect |
|---|---|---|
| F1 `,` and `;` may not stand behind a name | **no** | a released name is hidden |
| F2 `[` may not stand in front | **no** | a released name is hidden |
| F3 the pair keeps the name without `.json` | **no** | E1 again, by a block whose version id ends in `.json` |
| F4 the pair keeps the sum in small letters | **no** | E1 again, by a block with the sum in capitals |
| F5 any whole name in the line opens every name | yes | a staged name is printed |
| F6 only the last pair is remembered | yes | a held sum is printed |

**7. The READY's sentences.**
- **Limit 11:** true for all four damaged forms I tried, except as in N1 and N2.
- **Limit 19:** true where checked. The other fields it names I take from the attack.
- **Limit 20:** true, but G1 is missing.
- **Limit 22:** true. I tried 12,287 characters on each side, and exactly the listed ones may touch a name; "blank" includes tab and line ends.
- **What item 16 can rely on:** 1 and 2 are true (nine calls, eight with bad or unreleased input, opened only the two metadata files and raised nothing; `withdrawn` wins). 3 is true but for G1. 4 I read only. 5 is true in my sample.

## Suites, one file at a time, on the package

| Test file | Result |
|---|---|
| `test_b140_loop_staged_name.py` | 34 pass |
| `test_release_status.py` | 13 pass |
| `test_watcher_loop_lane_a.py` (with read-only git data) | 30 pass |
| `test_walk_forward_gate_loop_hook.py` | 17 pass |

Nothing red, so none was run on main. Highest peak 518 MB; my replay probe reached 542 MB. Paths looked at first: every file goes to a temporary folder, and the only `/home/michael` hits are two comments in lane A.

**Runs that did not count.** My first grid gave every block C's path, which hid N1, so I corrected it and ran it again. My first replay sample had two false differences, from my own folder names in capitals, and its `SNAPSHOT_CHANGED` cases did not reach that refusal; I corrected both and ran it again.

No command was blocked. No memory stop. No commit, push, branch, stash, network or GPU use. The scratch folder `/var/tmp/s800a_scratch` is removed; the probes need trees made again.
