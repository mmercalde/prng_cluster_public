## Prior record

Searches of this step, in this worktree at `e221909`. Q = `X-M1-ITEM17|M1-ITEM17|ITEM17|withheld_beside|withheld_digests|note_version|snapshot_changed_text|shown_text`.
- `grep -lE Q` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`: no hit.
- `grep -rlE Q docs/exchange docs/drafts`: four files, all of Beta's round R1, on main since `e221909`: `docs/exchange/DEFERRED.md`, `LEDGER.md`, the review request, and `from_beta/X-M1-ITEM17_R1_BETA_REVIEW.md`.
- `grep -nE "B140|B201|B222|B226" docs/TODO_CONSOLIDATED.md`: the rows below.

**The governing record Beta's finding 1 asks for.** What stands on main:

| Where | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:443` (B140) | the two refusals print the label; "it must land before the loop's real mode" (owner, 2026-12-11 09:52) |
| `:504` (B201) | the label function; `agents/watcher_loop.py` is one of its callers to come |
| `:519` (B222) | item 5's check stops every read after the first release line; "the brief of M1 items 16 and 17 closes it before the first caller" |
| `:527` (B226) | item 6's first part; real writes stay refused |
| `:560` (C25) | REV9 is not on main, and its sha256 |
| `docs/drafts/m1_item5_landing_set_20261224/PROOF_RECORD.md:14-18` | the same limit, and "Q4 goes into the brief of items 16 and 17" |
| `docs/exchange/from_beta/X-M1-ITEM5_R1_BETA_REVIEW.md:56-64` | that Q4: a release line lets a digest pass before its rows are compared with the current version's newest draw. **Open; this package does not settle it. It belongs to the connection of real mode (item 16)** |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:65, 109-113` | items 16 and 17 in the plan; the withdrawn requirements stay out |

**Not on main and not in my tree:** `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored). Beta cites lines 575-576, 597-599, 5593-5600 and 5626 of it. I have not read them.
As Beta reports them: 5593-5600 is the delegated ruling for items 16 and 17 (the loop must not open the draw file before release; how pointer and ledger are linked; the clean-up at the source is item 5's; it speaks of one marked test, and this package has two), and 5626 settles how strictly notices are shown. The lead should put the exact text beside this file.

| Item | Label |
|---|---|
| E1 to E5, N1 to N4 | ALREADY RECORDED: ATTACK_s791a.md |
| Q1, Q3, Q6, Q7, Q8 | ALREADY RECORDED: Beta X-M1-ITEM17 R1 |
| G1 to G8; D1 to D8 | ALREADY RECORDED: ATTACK_l068a.md; ATTACK_l079a.md |
| E1 and E4 exclude each other; limit 22 | NEW |
| Anything that changes a ruling | none |

Not searched: `logs/`, other machines, archives, the private repository, REV9 itself (its line numbers here are carried).

## Status

BUILT: yes, but for E4, which cannot hold together with E1 (limit 11). Last corrections, after the attack s791a. No one else has read this round yet.

Base: e2219096c9e1f5b960b53daab9c188436b73d878
Proof and scratch folders: `/var/tmp/s796a_scratch` and `/dev/shm/s796a`, removed at the end (REPORT_s796a.md).
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s796a_inputs`: no error. No memory stop. Nothing here measures hit rate.

This file replaces READY_i17_s788a.md. "Carried" means taken from that file and not run again.

## Files

| File | sha256 on main | sha256 now |
|---|---|---|
| `agents/watcher_loop.py` | `47984dd5a59d8248ebb767e346f692a324967d5dc22901f3f115fda00dc9cb3f` | `34857bc59f976a04f7555b5d9b166b2755cf351aa0e11539cf394afa35bc829f` |
| `utils/dataset_release.py` | `0bdba7f79c7f71c4ebbed56cd8295013e401efd388b2fe0fc21e855208668152` | `cf8c536b554308657e4288141be623280d0f49faf48437ee54857d5fa8f42922` (as Beta read it) |
| `tests/test_dataset_release.py` | `889f6f6032558c29d8f9aa539dbdf99a62ee93683d465056566d8ef30aeb8d06` | `9e5bea50d37d6bcf3087f632393cec72f12b004d921091d58e4f44b459cd943a` (as Beta read it) |
| `tests/test_release_status.py` | new | `30d79176837c129986da20092ce5c4a40484ef6ffc2856ec5c0edf8b8d3f28e2` (as Beta read it) |
| `tests/test_b140_loop_staged_name.py` | new | `6db8675d6adb5926c9d56d0a3756eb29f7ee2349266b7549a727fc08fd57f731` |

`package_i17_s796a.diff` applied to a clean tree of the base gives these five files, and so does `package_i17_s788a.diff` followed by `delta_since_s788a.diff`.

## What this round did

L = `agents/watcher_loop.py`, B = `tests/test_b140_loop_staged_name.py`. Only these two changed: L by 19 lines in and 12 out, comments included.

| Point | Result | Where |
|---|---|---|
| E1 | closed. The loop remembers name and sum together beside each held digest. A released version clears a digest only for its own exact pair | L:566-581, B:312 |
| E2 | closed. A name counts as released only if it is a whole version name ending in its own sum's 12 digits. The last pass shows it only when it stands by itself | L:530-533, 558-562, 612-616; B:506, 523 |
| E4 | **not closed**, and a little wider than before: limit 11 | L:567-569 |
| E5 | closed. P2, P3, P4, P6, P7, P8 and P10 each turn a test red | B:259, 293, 420, 506, 682 |
| Words | limits 11, 14, 19 and 20 corrected, 22 and 23 new; "What item 16 can rely on" 3 corrected | below |

Runs and results: `REPORT_s796a.md`.

# Carried from s788a, with the line numbers brought up to date

## Finding by finding

| # | Result | What and where |
|---|---|---|
| G2 | done | Eight new tests and one sharper check in `tests/test_b140_loop_staged_name.py`. All nine faults are now caught (below) |
| G3 | done, rest stated | `agents/watcher_loop.py:529-538, 601-627`: digests of a noted version are hidden from 5 digits on, in capitals too, and glued to other hex digits. An upper-case name becomes the label. Limits 4 and 5 |
| G5 | done for `load_rows`; `EXEC CMD` stated | `agents/watcher_loop.py:1675-1684`: outside replay the error becomes the refusal `DATASET_UNREADABLE` with its text through the last check, and the first error is not chained to it. In replay today's error goes on untouched. Limit 2 |
| G6 | done | `utils/dataset_release.py:27-29` and limit 7 quote the design. Behaviour unchanged |
| N1 | done, one line | `utils/dataset_release.py:217`: any error of an odd path object gives `BAD_ARGUMENT`. `check_released` and `read_pointer_identity` share that helper, so they now refuse such an object instead of letting its error out |
| G1 | done in this step | `utils/dataset_release.py:544-552`; next two sections |
| G4, G7, G8, N2, N3, N4, N5 | stated | Limits 6, 3, 10, 11, 8, 12, 13 |

## Order of landing (G1)

**The reads no longer depend on item 6's repair.** `_reconcile_release_record` (`scripts/stage_release.py:710-722`) copies the last line of the
current version and adds `phase: "released"`. On a `bootstrap` line that gives a line with both `kind` and `phase`. l072a called it damaged, and
every later read was refused. It is now read as what it is: a `bootstrap` line of that digest, which releases it. So this package and item 6's next one can land in either order.

Item 6's next package still makes that step take only `releasing` lines without a `kind`, so that no such line is written on a real stream. That script is not changed here.

## Which copies the repair step can make

The step writes one value of `phase`, the word `released` (`:720`). That value is accepted on a `bootstrap` line, and no other: `releasing`, an unknown word,
null or a list stay damaged. No program on main writes `kind` at all, and main writes `releasing` only on lines without a `kind` (`:775`).

I ran the real step on made-up streams in which each kind was the last line of the current version:

| Last line of the current version | The copy | Reads after it | Can it happen? |
|---|---|---|---|
| `bootstrap` | `bootstrap` + `released` | go on | yes: the first version is current before any record exists |
| `pending_root` | `pending_root` + `released` | stop | not by the design: see below |
| `withdrawn` | `withdrawn` + `released` | stop | not by the design: see below |
| `root`, `intent` or `completed`, `main` | `root` + `released` | stop | not by the design: see below, and limit 17 |
| any of these, then `releasing` | a plain `released` line | go on; a withdrawn digest stays refused | this is the order the design gives |

- **`pending_root` and `root`:** a root becomes current only through `--release --root`, which writes the `root` line and then does "as `--release`" or, on the backlog branch, "as `--release --backlog`" (REV9 2435-2437; that branch writes the same lines). `--release` writes a `releasing` line without a `kind` before it moves the pointer. So the last line is that one.
- **`withdrawn`:** only a waiting candidate is withdrawn, never the current version, and not while a `releasing` line exists for it (REV9 5.5 rule 2). "A withdrawn digest can never be released."

So the check on `pending_root` and `withdrawn` stays. The step itself does not look at `kind`; these answers rest on the design, because the writer is not built yet.

## Why 5 digits

I recorded every line the loop prints in the attack's `probe_replay.py` (27 lines) and the builder's `replay_equal.py` (5 lines), took out version names, whole digests and time stamps, and listed the runs of hex digits left.

| Shortest part | Runs of that length or longer left in the 32 lines | Of 20,000 random digests, how many would change one of the 27 |
|---|---|---|
| 4 | one, from my scratch folder's name (`072a`) | 23 |
| **5** | **none** | **0** |
| 6 | none | 0 |

- So 5 is the shortest length that leaves every line of today's replay unchanged, whatever the digest is.
- 4 would also touch ordinary parts of the loop's other messages: the year in a draw key (`2040`), and letters in fixed words (`INTERFACE`, `default`, `graded`).
- Time stamps, cycle ids and labels must be stepped over. Without that, 67 of the 20,000 digests change a line at 5 digits.
- In replay the check does not run at all. This measurement asks what it would do to those texts in another mode.

What is left:
- Parts of 4 digits or fewer pass, also several of them with other characters between.
- **Corrected (Beta Q8, D3):** three word parts of 5 are left in the loop's fixed words, not one: `eadab` in `UNREADABLE`, and `eadba` and `adbac` in `readback`, which stands in the stop reasons `gate_generation_readback_failed` and `gate_readback_mismatch` (`agents/watcher_loop.py:2031, 2047`). When a withheld digest holds one of them, the shown word is damaged; the cycle record keeps the right word.
- **Corrected (D7):** a number of 5 or more digits (a process id, a count), a gate decision id (24 hex digits; about 1 in 1,100 by the attack's count) or a released digest can share 5 digits with a withheld one and be hidden without need.
  For two whole digests the chance is about 1 in 290. This errs towards hiding.

## Table 1: fields of the release record lines (the writer must follow this)

Line numbers are of the REV9 file. All lines keep `schema` = `tfm.e2e.release_record.v1`. Since l072a only the `phase` of `bootstrap` changed.

| Line | Field | Given or chosen | Read here |
|---|---|---|---|
| all | `sha256`, 64 lower-case hex digits | the digest is given (2604, 2617); the name is today's | needed |
| the four | `kind`: `bootstrap`, `pending_root`, `root`, `withdrawn` | the words are given (1182-1189); **the field name `kind` is chosen here**. It cannot be `phase`, because 2623 gives a `root` line its own `phase` | needed |
| release lines | no `kind`; `phase` = `releasing` or `released` | today's lines | needed |
| `root` | `phase` = `completed` | given, 2623 | needed |
| `root` | `phase` = `intent` | **chosen here**, for a line written before completion (2621). Every `root` line goes before the ordinary `releasing` line, also on the backlog branch (limit 17) | needed: one of the two |
| `root` | `placement` = `main` or `beside` | given, 2618-2619 | needed |
| `bootstrap` | the writer gives no `phase` | **chosen here** | `phase: released`, which main's repair step adds to its copy, is read as the plain line; any other `phase` stops every read |
| `pending_root`, `withdrawn` | no `phase` at all | **chosen here**: a line with both is damaged | a `phase` there stops every read |
| `bootstrap` | `record_count` (the 18,068 records) | the fact is given, 2605; **the name is chosen here**, as in the pointer | not read |

The other facts of 2616-2619 decide nothing here and are not read. A line without a needed field, or with another value in it, is damaged and stops every read.

## Table 2: messages of `agents/watcher_loop.py`

65 sites: every `LoopRefusal(...)`, `print` and `self.out`. The file has no logger call. 18 can carry such a value, and all 18 are covered (15 before this round; the three marker sites moved up).

| Site (line now) | What can reach it | What was done |
|---|---|---|
| `_freeze` `SNAPSHOT_CHANGED` (1396) | version id and the whole dataset block | labels and the names of the differing fields; today's text once every version in the block is released and no digest in it is still withheld |
| `pin` `STREAM_OUTSIDE_WORKSPACE` (1673) | the version file's path | the label; today's text after release |
| `pin` `DATASET_UNREADABLE` (1684), new | the version file's path, in an error of `load_rows` | last check |
| `assert_no_live_children` `CHILD_UNKNOWN` (834) | a command line with the version's path, cut at 200 characters | names, also cut ones, become the label; only a whole released name is shown |
| `_freeze` `SNAPSHOT_CHANGED` (1392) | the snapshot's path: a cycle id, no digest | text unchanged; a test shows that no content is printed |
| `_gate_open`, `_gate_hook` (1321, 1342) | texts of gate errors, one of which wraps any exception | last check |
| `bind_stream` `STREAM_CROSSED` (489, 504), `check_runs_dir` (472), `load_fixture` (1220, 1224), `_approval_preamble` `NO_SUCH_CYCLE` (2178) | an argument the operator typed | last check |
| `_approval_refusal` (2211) | values from the approval files | last check |
| `load_workspace` `WORKSPACE_MODE` (287), `WORKSPACE_PATH_MISMATCH` (289), `require_execution_set` (310) | a value of a damaged marker, before a workspace exists | last check without a workspace: every version name becomes its label, every run of 64 or more hex digits the fixed word |
| `main_entry` `print` (2366) | every refusal | is itself the last check |

The other 47 cannot carry one:

| Sites | Reason |
|---|---|
| `load_workspace` (3) | the marker's path, its read error and fixed words |
| Step 1 and Step 5 declaration and argv (3), `C13_*` (2), `GATE_MODULE_MISSING`, `GATE_STATE_ROOT_MISMATCH` (2) | manifest, script, module or gate folder paths and fixed words |
| `WORKSPACE_BUSY`, `APPROVAL_STILL_RUNNING`, `CHILD_STILL_RUNNING` (3) | process id, role, times, counts, cycle folder |
| `bind_stream` folder, binding and ledger refusals (3) | paths of the pointer, ledger and binding files |
| `SEAL_K_INVALID` (5), `STEPS_NOT_ALLOWED_V1` (1), `EXPECTED_SEAL_TARGET` (1) | numbers and draw keys; keys do not count as the name (5.8.1 rule 1) |
| checkpoint refusals (3; the 6 `ValueError` texts end in one of them) | paths and row counts of the scored, sidecar and model files |
| cycle state refusals in `reconcile`, `_reconcile_approval`, `pin`, `run`, `_approval_preamble` (10) | cycle ids, states, fixed reason codes, request id, path of the pending file |
| `StepHook.refuse` (1) | only its code is used |
| `self.out` (5) | cycle id, state, fixed reason, step list |
| `main_entry` argument refusals (5) | fixed words |

These 47 pass the last check too. That count is an inventory, not a proof of what each prints (Beta Q7).
The records in the cycle folder keep the real values (5.8.1 rule 4).

## Tests

| Test file, one at a time | Main | This package |
|---|---|---|
| `tests/test_b140_loop_staged_name.py` (34 tests) | 24 of the earlier 31 red (carried) | 34 green, none marked |
| `tests/test_release_status.py` (13) | new | 13 green |
| `tests/test_dataset_release.py` | 40 green (main's own file) | 46 green |

The other suites, the ones not run and why, and the runs with each fix taken out are in REPORT_s796a.md and, carried, in REPORT_s788a.md.
Carried: the planted faults of l072a (33 of 33) and l077a (10 of 10), and the attack's (22 of 26 new, 9 of 9 old).
`test_a_noted_digest_is_hidden_in_every_form` in those records is now `test_sampled_hex_forms_of_a_noted_digest_are_hidden`.

## Limits

1. The freeze log and error texts of `miner/dataset_authority.py` still name a staged version when the loop freezes it. Item 5's callers change that. **It must be closed before real mode.**
2. **Also before real mode (D2):** `agents/watcher_agent.py:3186` logs `EXEC CMD` with the history path; `:3872` prints and `:3202-3203` logs again what a step prints, so a Step 6 error with the version file's path (`prediction_generator.py:2010`) gets out. An owner notice's record may keep the version's name and digest (`pool_contract.py:544-545`); by Beta's reading only what is displayed or backed up must hide them.
3. (G7) Two tests hold limit 1 as it is today: `tests/test_b140_loop_staged_name.py:639` and `:656`. Each asserts the version's name in one place, the freeze log or the error text. When item 5's callers change that, their last line fails and becomes the hiding check, in the same package. They are ordinary tests now, no longer marked as expected to fail.
4. Digests are withheld only for versions the loop has read in that process. A bare digest in a text printed before that passes: a gate error before the first pin, or a stray process when `context.json` cannot be read. Names are hidden there too.
5. Of a withheld digest, parts of 4 digits or fewer pass. So does a digest written another way, such as base64, a decimal number or backwards (D5); no code was found that writes one so.
6. (G4) The size of the version file counts as its name (REV9 5.8.1 rule 1), and the last check does not look for it. No message of the loop carries a size today.
7. A pending root or withdrawn version is refused to the grader and release roles too, as the design orders (REV9 1251-1252). How item 6 reads such bytes, and how the grade of a root on the backlog branch is made, is open and is item 6's.
8. (N3) `release_status` believes the digest the pointer declares, and says "released" for an older released version even while the current version file is missing or altered. `check_released` refuses in those cases.
9. **Corrected.** The publication root the loop asks about is the folder of the pointer named in the workspace marker. With no `predictions/` folder, or with no release record in it, the pointer keeps its authority: the version it names is released. A missing current pointer, or a release record that exists and cannot be read, gives unknown, and the label is shown.
10. (G8) The site test counts sites. A version added to the text of a site already listed as "cannot carry one" is not noticed.
11. (N2, D6, E4) **Corrected.** What the loop noted about a version's name and own sum holds until it notes that version again. Released and then withdrawn: the name stays shown. Unreleased and then released: it stays hidden.
    A pointer sum is different. If one damaged block in this process paired it with another name or another, missing or odd version sum, it stays hidden until the process ends, also after the right block is noted. `SNAPSHOT_CHANGED` then gives the short text: both version names and the fields that differ.
    E1 and E4 cannot both hold: a right block after a damaged one of its own version, and a second damaged block that claims a staged pointer's sum, give the loop the same facts, so E1 wins.
    New against s788a: a wrong or missing *name* beside the right version sum now has this effect too.
12. (N4) `STREAM_OUTSIDE_WORKSPACE` shows the label without the folder, though the folder is what is wrong.
13. (N5) A misspelt `kind` with an invisible or foreign letter beside `phase: released` is read as a plain release. The writer is our own program.
14. A version name the loop has not itself looked up (a typed argument, for instance) shows as a label outside replay, also after its release. So does a released name that is not whole or does not stand by itself (limit 22).
15. A withdrawn digest is refused even if the current pointer names it.
16. Only errors of `load_rows` are caught in `pin`. Another error that is no `LoopRefusal` still leaves the loop with its own text.
17. (Q8, D1, D8) If a `root`, `pending_root` or `withdrawn` line is ever the last line of the current version, main's repair step makes a line that stops every read. It happens if a `root` line is written after the `releasing` line and the step crashes behind the pointer move, if a pointer moves to a root without a `releasing` line, or if the current version's own bytes are registered as a root. **Work for item 6** (next section).
18. (D4) Four faults no test would catch: digits after a time stamp and a dash skipped too; only `OSError` and `ValueError` caught around `load_rows`; an `intent` line with a bad `placement` let through; look-alikes of `sha256` and `schema` let through. The code does all four right.
19. (E1, E3) **Corrected.** A digest is held back only once this process has seen it beside a version not found released. From then on it stays held back until every pair it stood beside is found released (a version's own sum: until that version is).
    Before that, a damaged context of a released version is printed whole with whatever staged digest it holds: the staged pointer's sum or the staged version's own sum, in `manifest_sha256`, `lineage_id`, `record_count` or an unknown key. The version's own sum also passes as a folder name in `path`. The same goes for a pointer sum seen only beside released versions.
    The strict rule (print the block only when each digest is proven) would change today's text for two released versions, because the block holds nothing that proves it.
20. (N2, N3) **Corrected.** Before a workspace exists, a version name written in full, or cut at its end, is a label even if that version is released. This holds for a damaged replay marker too. Three things follow or remain:
    - A digest of fewer than 64 digits passes.
    - A name that lost its front (`20400103T...Z-657d69610bd8.json`), or is written with `_` or another dash, is not seen as a name and keeps its 12 digits.
    - A folder in the loop's own path that is named with 64 or more hex digits is shown as the fixed word, so `WORKSPACE_PATH_MISMATCH` does not fully say where it ran.
21. When `context.json` cannot be read, a stray process's line shows the label even for a released version.
22. (E2) After a release, a name is shown only as the whole name, with or without `.json`. It may touch a blank, a quote, `/`, `=`, `(` or `[` in front, and a blank, a quote or one of `, : ; ) ]` behind. Anything else gives the label. So a stray process's line that the scan cut inside a released name now shows the label, where main shows the cut name.
23. Two small ones. A version id with a released sum's 12 digits but another time stamp counts as whole; it shows that time stamp, which a label shows too. And (N4) a half-built workspace object without `watch_pointer` raises `TypeError` in `note_block`; `load_workspace` refuses such a marker first.

## Work named for other items

- **Item 16, links in the metadata paths (Beta's finding 2).** `release_status` follows a link at `daily3_current.json` or `predictions/release_record.jsonl`, so a link there to a staged file makes it open that file (`utils/dataset_release.py:278-308`, `:366`, `:475-486`, `:589-594`). Its "opens nothing else" (`:4-6`, `:579-583`) assumes that neither is a link, and `tests/test_release_status.py:70-71` cannot see the difference. `_isolated_file` in `scripts/stage_release.py:212-222` is the existing check to reuse when real mode is connected.
- **Item 6, the order of the `kind` lines (Q8, D1).** Every `root` line goes before the ordinary `releasing` line, also on the backlog branch, and `_reconcile_release_record` (`scripts/stage_release.py:710-722`; the copy is at `:717-722`) takes only `releasing` lines without a `kind`.
- **Item 16, the row check of item 5's Q4** (see "Prior record").

## What item 16 can rely on

1. `release_status(sha256, root=...)` answers released, not released or unknown without opening a draw file as long as neither metadata path is a link, and does not raise for a bad argument, pointer or record.
2. Reads go on after a `bootstrap` line if the writer uses the fields of table 1, also after main's repair step has copied that line. `withdrawn` still wins.
3. **Corrected.** `shown_version` and `shown_text` give the label for a version name written in the usual form unless it is the whole name of a version found released, standing by itself. They hide, from 5 digits on, a digest noted beside a version not found released, until every pair it was noted with is found released (a version's own sum: until that version is). They do not know a digest that was never noted (limits 4 and 19), nor a name in another form (limit 20).
4. New messages through `LoopRefusal` or `self.out` pass the last check; the site test makes the builder list each new site.
5. Replay output is unchanged for a valid replay marker, and the refusal of every other mode is still in `load_workspace` for item 16 to change. Limits 1 and 2 must be closed before real mode.
