# READY: the v1.4a documents landing set, r2 (s726a, 2026-12-23; r1 was s724a)

## Prior record

**Searches run** on `ea7e1b2` (r2 adds no new subject; the searches check that the four corrections are not decided elsewhere):

- `git grep -nE 'Every slot works|every slot|Free slots|Resource allocation|signed authorization'` over each of
  `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
  `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `CLAUDE.md`, `AGENTS.md`.
- `git grep -nE 'v1\.4a|v1_4a|v14a'` over the same scopes.
- `scripts/todo_landing_check.py` read whole (347 lines), not run.
- r1's own Prior record (s724a) and the reading of r1 (`READ_v14a_docs.md`, s725a) were read whole from the inputs; their searches are
  not repeated here beyond the two commands above.

**Found:** both commands print nothing in those scopes. No tracked file there holds "Every slot works", "Free slots", "Resource
allocation", "signed authorization" or a v1.4a record; the 2026-12-19 07:46 item 6 rule is only in the git-ignored ruling file (as
s724a and s725a found).

| Item r2 raises | Label |
|---|---|
| The sentence "This changes the board rule ..." taken out of CLAUDE.md and AGENTS.md | NEW (a correction of r1, by the owner's rule for this set: nothing is added that he did not say). It removes a sentence that CHANGED A RULING (owner 2026-12-19 07:46 item 6); r2 itself changes no ruling |
| The heading over his section 3 is his own title "Resource allocation" | NEW (correction of r1; s725a GAP-1) |
| "four of the rows" pointer; "signed" taken out | NEW (s725a NIT-1, NIT-2) |
| The to-do list: two added lines only; the earlier line and row B156 as HEAD has them | NEW (s725a GAP-2); the landing form itself is ALREADY RECORDED (`scripts/todo_landing_check.py` C2) |
| The ruling append is done; no step appends it | ALREADY RECORDED (lead, 2026-12-23 7:57 PM, ruling file lines 5708-5824; s725a GAP-3) |
| The staging script and its sums file are not landed | ALREADY RECORDED (advisor 2026-12-23 8:04 PM) |
| Workflow 6a against the review classes | ALREADY RECORDED as s725a NIT-3; the advisor's; nothing changed |

**Not searched:** the host and the live ruling file (not opened in r2; the append is taken as done on the lead's word), the ser8 archives,
the private repository, the project documents outside the repository (`claude/`, the handoffs, the M1 table), the Kamrui.

## First: the to-do landing check refuses r2 without the hash fill-in

**Yes, it would refuse.** `scripts/todo_landing_check.py` check C2 (docstring lines 13-14; code `check_c2`, lines 172-184): a table row
that matches "this commit" (`THIS_COMMIT_RE`, line 46) and whose text is also a row of the base file (`base_rows_text`, lines 319-320)
is a finding (lines 179-183, "row says 'this commit' but was not changed by this landing; put the real landing hash in"). In r2, row B156
(to-do line 430 after the apply) still says "DONE this commit (2026-12-23)", exactly as on `ea7e1b2`, so C2 reports it and the check
exits 1. The staging script runs this check in its dry clone (check E), so **the script ends NOT READY on r2 as built.**

The earlier top line still saying "at this commit" does **not** by itself cause a refusal: check C4 (lines 203-226) takes the first line
in the first 30 (`CURRENCY_SCAN_LINES`, line 37) that matches "Brought current <date> at \`<hash>\`" (`CURRENCY_RE`, line 45); neither
"at this commit" line matches, so C4 reads the `b11ce2f` line (to-do line 8). `b11ce2f` is 10 commits behind `ea7e1b2`; the limit is 15
(`DEFAULT_MAX_BEHIND`, line 38). C4 passes on `ea7e1b2` and would fail once main is more than 5 commits past `ea7e1b2`.

**Written for the advisor's ruling, not in the package:** `not_landed/todo_hash_fill_optional.diff`, the two hash fill-ins of r1 alone,
applying on top of r2 (`git apply --check` on a tree of `ea7e1b2` + r2: passed): the earlier line "at this commit" becomes
"at \`665e8b4\`" and row B156 "DONE this commit" becomes "DONE \`665e8b4\`". Both lines are then byte-equal to r1's. If it is ruled in,
the new top line's "No row changes." would no longer be true (row B156's cell changes) and would need the r1 words back ("Row B156 got
its landing hash \`665e8b4\`. No other row changes."); that third change is not in the optional diff.

**documents only: yes** — `AGENTS.md`, `CLAUDE.md`, `docs/BETA_FOUR_TRACK_STRATEGY_v1_2_20261209.md`,
`docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md`, `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/drafts/v14a_docs_landing_set_20261223/READY_v14a_docs.md`,
`docs/drafts/v14a_docs_landing_set_20261223/CHANGED_SENTENCES.md`, `docs/drafts/v14a_docs_landing_set_20261223/RULING_APPEND.txt`,
`docs/drafts/v14a_docs_landing_set_20261223/package_v14a_docs.diff`, `docs/drafts/v14a_docs_landing_set_20261223/landing_paths.txt`.

**SET READY TO STAGE: yes, with the refusal above.** Documents only. No code, no test, no new tracking file.

Base: ea7e1b2747ce2eff98e9a336b73ea8d9e6a7b38c
Proof and scratch folders: none (no test run). s726a's scratch trees were in one `mktemp -d` folder under `/tmp` on the Kamrui, removed
at the end of s726a. Once the script runs, on VM101: `~/tfm_worktrees/v14a-docs-land-20261223/` and `~/s726a_dry/v14a-docs/`; remove
both at landing (byte-check, `chmod -R u+w`, then `rm -rf`).
STOPPED-MEMORY: none. Tests run: 0. Nothing here measures hit rate.

## What lands (11 paths: 7 new, 4 modified)

| Path | new / modify | What |
|---|---|---|
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md` | new | the owner's file unchanged; sha256 `9f8067e194af8cb94498f4cafe092a9d0c26763815214164b0596d6a35e6c55d` |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md` | new | the same; sha256 `d2067b98ef07007556ed75fe16958abbb2bc189280fe6e92a065f15911670615` |
| `docs/BETA_FOUR_TRACK_STRATEGY_v1_2_20261209.md` | modify | one line at the top: historical, superseded by v1.4a on 2026-12-23, naming the two files (unchanged from r1) |
| `CLAUDE.md` | modify | one new section, 51 lines, before "## Prior record first" |
| `AGENTS.md` | modify | the same 51 lines, byte for byte, before "## 2. Who decides" |
| `docs/TODO_CONSOLIDATED.md` | modify | exactly two added lines and no other change: a new top "Brought current 2026-12-23 at this commit" line (line 5) and one section 0 line (line 233). The earlier top line and row B156 are as on `ea7e1b2` |
| `docs/drafts/v14a_docs_landing_set_20261223/` (5 files) | new | this READY, `CHANGED_SENTENCES.md`, `RULING_APPEND.txt`, `package_v14a_docs.diff`, `landing_paths.txt` |

Not landed (advisor 2026-12-23 8:04 PM): `stage_v14a_docs.sh` and the folder's `SHA256SUMS`, and `todo_hash_fill_optional.diff`. They
stay in the r2 folder's `not_landed/`.

The two added to-do lines have no blank line around them, as ordered. In rendered Markdown each joins the paragraph next to it (line 5
with the earlier top line, line 233 with the "Observation Console" line); the raw lines are separate. A blank line after each would be two
more added lines; not done.

## What r2 changes from r1 (and nothing else; `DELTA_r1_to_r2.md` in the r2 folder has the whole diff)

1. **The sentence is out of both rule files.** "This changes the board rule "Every slot works" (owner, 2026-12-19 07:46, item 6, in the
   same ruling file) for a slot with no necessary work ready." is removed from `CLAUDE.md` and `AGENTS.md`. It was not the owner's words.
   The line keeps its first sentence, the workflow layout's own "An unused agent slot is not a defect when no necessary, independent
   assignment is ready." No blank line was left dangling (the sentence was the end of a line).
   **This landing still bears on the owner's rule of 2026-12-19 07:46, item 6 ("Every slot works"; its 6c: "An empty slot on any board
   needs its reason").** That rule is in no tracked file; its only text is the git-ignored ruling file. His section 3 ("The objective is
   no longer to keep every available agent occupied.") and the workflow layout he approved speak to the same ground. How the two fit, and
   whether 6c stands, is his to say; the set says nothing about it now.
2. **His section 3 is under his own title:** "**Resource allocation** (owner, 2026-12-23, his authorization section 3, his words):", the
   form of the other two headings. The quote itself is unchanged.
3. **The four-roles pointer is true:** "(four of the rows of section 3 of the workflow layout, the four sessions; section 3 has the rest,
   and their full duties are there)". The Michael and Team Beta rows are not carried. "signed" is out of the to-do section 0 line; it was
   in no other tracked file of the set except `RULING_APPEND.txt`'s header, which stays byte-equal to r1 by order.
4. **The to-do list:** two added lines only (above). The new top line no longer says row B156 got its hash; it says "No row changes."

Not touched: the two Beta documents (byte-equal to the owner's files, `cmp`), the v1.2 line, his quoted words, the four roles table rows,
`CLAUDE.md:416` ("Gemini writes no code that lands."; line 467 after the apply), the rig-boot lines, `RULING_APPEND.txt` (byte-equal to r1).

## The ruling append: DONE

The authorization block is already in the ruling file: appended by the lead, 2026-12-23 7:57 PM, ruling file lines 5708-5824, byte-equal
to `RULING_APPEND.txt` (s725a, `cmp`). **Nobody appends it again.** No step of this set or its script appends it.

## Left for the advisor (nothing changed)

- **Workflow 6a against the review classes** (s725a NIT-3): the workflow layout's section 6a ("Codex-built code receives independent
  Claude attack and Gemini review (not Beta)") next to `CLAUDE.md` "Before-commit review classes" and the `AGENTS.md` table "What you
  review, and when". They would meet only for Codex-built code of a Beta before-commit class. The advisor's.
- The optional hash fill-in (first section).
- Left out, as in r1: `CLAUDE.md:416` Gemini line, the rig-boot lines, row B130, the handoff references (project documents, the lead's),
  the execution board revision.

## Checks made here (no test, no repository program run)

- `git apply --check --whitespace=nowarn package_v14a_docs.diff` on a fresh `git archive ea7e1b2` tree with its own `git init`: passed;
  applied. The two Beta documents `cmp` equal to the owner's files after the apply.
- Conflict-marker lines in the diff and in the six files after the apply: 0.
- `git check-ignore --no-index -v` for the eleven paths, in the worktree and in the applied tree: nothing printed (rc 1).
- Package tree (`ea7e1b2` + r2, throwaway index in a scratch repository): `0d7c70b1fa42e69afdd7fabe6d159b61880fb198` (r1 was
  `1dbe8e5e8da8aafcc618f49abb6c2b34098e181e`; base tree `ad9befa20556c7d61909bcad04587e856790cd51`). The full expected tree also holds
  this READY, so its value is in s726a's report, not here; the script builds and checks it at run time.
- `bash -n not_landed/stage_v14a_docs.sh`: rc 0. Not run.

## Collision with other sets

This diff adds a line at the top of `docs/TODO_CONSOLIDATED.md`. Any other set built on `ea7e1b2` that edits the top lines or row B156
collides; whichever lands second is refitted. The script refuses when the to-do list was last changed by anything other than `665e8b4`.

## What the finisher still owes

1. The advisor's ruling on the hash fill-in. Without it the script stops at the to-do landing check (C2, row B156).
2. Then, on VM101, as michael, with main clean: `bash <copy of the r2 folder>/not_landed/stage_v14a_docs.sh`. It stages `records/` only.
3. Give the owner the `owner_land.py --worktree v14a-docs-land-20261223 ...` command the script prints (only when every check passed).
4. Update the pasted Project-instructions copy of `CLAUDE.md` (its lines 3-5).
5. Byte-check the landing, remove the staging folder and the dry clone, and forward the Kamrui and SER8.

## Proposed commit message (in the form of today's landings)

`docs: Four-Track v1.4a is the governing execution strategy (owner authorization 2026-12-23); documents only; the two Beta documents copied unchanged into docs/; v1.2 marked historical; CLAUDE.md and AGENTS.md quote his sections 3, 4 and 6 under his own titles and four of the workflow layout's role rows; the sentence on the 2026-12-19 board rule taken out (not his words); to-do list: one Brought-current line and one section 0 line; record in docs/drafts/v14a_docs_landing_set_20261223 (the staging script and its sums file not landed)`
