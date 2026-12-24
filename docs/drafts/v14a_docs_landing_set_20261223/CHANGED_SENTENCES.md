# CHANGED_SENTENCES: every sentence the v1.4a documents set adds to CLAUDE.md and AGENTS.md (r2, s726a, 2026-12-23)

Base `ea7e1b2`. Redone from the r2 diff (`package_v14a_docs.diff` in this folder). Nothing was removed or reworded in either file at
HEAD: every row below is an addition, so the old text is "(none)". The same 51-line section is added to both files, byte for byte:
CLAUDE.md lines 95-145 (before "## Prior record first"), AGENTS.md lines 87-137 (before "## 2. Who decides"). Line numbers are those
after the r2 package is applied. Blank lines and the bare ">" spacer lines inside quotes are not listed. Where one line holds more than
one sentence, each sentence is its own row; the rows of one line, joined with one space, are that line. "auth." =
`OWNER_AUTHORIZATION_FOUR_TRACK_v1_4a_20261223.md` (sha256 `80bd6d8e…`); "workflow layout" =
`docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md` (sha256 `d2067b98…`).

Changed from r1 (s724a): the sentence "This changes the board rule "Every slot works" (owner, 2026-12-19 07:46, item 6, in the same
ruling file) for a slot with no necessary work ready." is taken out of both files (it was not the owner's words); the heading over his
section 3 is his own title, "Resource allocation" (was "Free slots"); the four-roles pointer says four of the rows. No other row changed.

| File | Line | Old text | New text | From |
|---|---|---|---|---|
| CLAUDE.md | 95 | (none) | ## Governing execution strategy: Four-Track v1.4a (owner, 2026-12-23) | plain pointer: title; date of his authorization (auth. line 4) |
| CLAUDE.md | 97 | (none) | The current governing execution strategy is v1.4a, in two files: `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md` and `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md`. | his section 1: "identify v1.4a as the current governing execution strategy"; the two paths |
| CLAUDE.md | 97 | (none) | The owner approved both on 2026-12-23: "OWNER APPROVED — GOVERNING DEVELOPMENT DIRECTION" (his authorization, word for word, in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, git-ignored). | his status line (auth. line 5), by sed; plain pointer to the ruling file (his section 1: "Record this owner authorization in the existing rulings file") |
| CLAUDE.md | 97 | (none) | `docs/BETA_FOUR_TRACK_STRATEGY_v1_2_20261209.md` is historical. | his section 1: "Preserve the previous strategy documents as historical records"; a path |
| CLAUDE.md | 99 | (none) | **Necessity before development** (owner, 2026-12-23, his authorization section 4, his words): | plain pointer: heading for his section 4 (auth. line 55) |
| CLAUDE.md | 101 | (none) | > Every development assignment must establish: | his words, authorization section 4, line 57 |
| CLAUDE.md | 103 | (none) | > - The existing owner requirement. | his words, authorization section 4, line 59 |
| CLAUDE.md | 104 | (none) | > - What TFM already provides. | his words, authorization section 4, line 60 |
| CLAUDE.md | 105 | (none) | > - The exact remaining operational gap. | his words, authorization section 4, line 61 |
| CLAUDE.md | 106 | (none) | > - Why configuration or reuse is insufficient. | his words, authorization section 4, line 62 |
| CLAUDE.md | 107 | (none) | > - The smallest sufficient action. | his words, authorization section 4, line 63 |
| CLAUDE.md | 109 | (none) | > No agent or advisor may introduce a new gate, mandatory wait, authority mechanism or definition of success without my explicit approval. | his words, authorization section 4, line 65 |
| CLAUDE.md | 111 | (none) | > This applies equally to Alpha and Beta. | his words, authorization section 4, line 67 |
| CLAUDE.md | 113 | (none) | **Measure of progress** (owner, 2026-12-23, his authorization section 6, his words): | plain pointer: heading for his section 6 (auth. line 83) |
| CLAUDE.md | 115 | (none) | > Our dominant measure of progress is now: | his words, authorization section 6, line 85 |
| CLAUDE.md | 117 | (none) | > **How much closer is TFM to operating and learning independently?** | his words, authorization section 6, line 87 |
| CLAUDE.md | 119 | (none) | > Report operational blockers eliminated, unnecessary work prevented, existing components integrated and remaining acceptance requirements. | his words, authorization section 6, line 89 |
| CLAUDE.md | 121 | (none) | > Commits, test counts, agent utilization and review rounds are supporting evidence—not the objective. | his words, authorization section 6, line 91 |
| CLAUDE.md | 123 | (none) | **The four roles** (four of the rows of section 3 of the workflow layout, the four sessions; section 3 has the rest, and their full duties are there): | plain pointer: names the workflow layout section 3 and says which of its six rows are carried (Advisor, Lead, Finisher, Launcher) and that the Michael and Team Beta rows are there (s726a, NIT-1) |
| CLAUDE.md | 125 | (none) | \| Role \| Primary responsibility \| Delivers \| Does not do \| | Beta's words, owner-approved: workflow layout section 3, line 53 |
| CLAUDE.md | 126 | (none) | \|---\|---\|---\|---\| | Beta's words, owner-approved: workflow layout section 3, line 54 |
| CLAUDE.md | 127 | (none) | \| **Advisor** \| Decide which necessary work should proceed and in what order \| Scoped orders, resolved dependencies, one consolidated owner report \| Run terminals, agents, commits, pushes or landings; invent new requirements \| | Beta's words, owner-approved: workflow layout section 3, line 56 |
| CLAUDE.md | 128 | (none) | \| **Lead** \| Own technical execution and independent review coordination \| Reviewed implementation packages, clear technical dispositions, canonical repository records \| Duplicate Finisher proofs, compete with its staging, or exceed delegated authority \| | Beta's words, owner-approved: workflow layout section 3, line 57 |
| CLAUDE.md | 129 | (none) | \| **Finisher** \| Turn reviewed work into verified, ready-to-land changes \| Proof records, staging, precise owner landing commands, post-land verification \| Redesign features, launch independent implementation efforts, or execute landings \| | Beta's words, owner-approved: workflow layout section 3, line 58 |
| CLAUDE.md | 130 | (none) | \| **Launcher** \| Allocate existing compute and agent slots to ready work \| Actual launches, resource-safe scheduling, Kamrui proof support \| Invent work to fill slots, change technical scope, or override host limits \| | Beta's words, owner-approved: workflow layout section 3, line 59 |
| CLAUDE.md | 132 | (none) | **Resource allocation** (owner, 2026-12-23, his authorization section 3, his words): | plain pointer: his own section title, "## 3. Resource allocation" (auth. line 43), in the form of the other two headings (s726a, GAP-1) |
| CLAUDE.md | 134 | (none) | > The objective is no longer to keep every available agent occupied. | his words, authorization section 3, line 45 |
| CLAUDE.md | 136 | (none) | > Allocate resources according to the actual bottlenecks preventing M1 completion. | his words, authorization section 3, line 47 |
| CLAUDE.md | 138 | (none) | > Prioritize finishing, integration, independent attacks, proofs and landings when these constrain progress. | his words, authorization section 3, line 49 |
| CLAUDE.md | 140 | (none) | > Reduce avoidable re-pinning, conflicting assignments, duplicated implementations and communication delays. | his words, authorization section 3, line 51 |
| CLAUDE.md | 142 | (none) | > Existing machine limits and authorization boundaries remain in force unless I explicitly change them. | his words, authorization section 3, line 53 |
| CLAUDE.md | 144 | (none) | The workflow layout he approved, section 1: "An unused agent slot is not a defect when no necessary, independent assignment is ready." | Beta's words, owner-approved: workflow layout section 1, line 19, by sed (brief point 3e) |
| AGENTS.md | 87 | (none) | ## Governing execution strategy: Four-Track v1.4a (owner, 2026-12-23) | plain pointer: title; date of his authorization (auth. line 4) |
| AGENTS.md | 89 | (none) | The current governing execution strategy is v1.4a, in two files: `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md` and `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md`. | his section 1: "identify v1.4a as the current governing execution strategy"; the two paths |
| AGENTS.md | 89 | (none) | The owner approved both on 2026-12-23: "OWNER APPROVED — GOVERNING DEVELOPMENT DIRECTION" (his authorization, word for word, in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, git-ignored). | his status line (auth. line 5), by sed; plain pointer to the ruling file (his section 1: "Record this owner authorization in the existing rulings file") |
| AGENTS.md | 89 | (none) | `docs/BETA_FOUR_TRACK_STRATEGY_v1_2_20261209.md` is historical. | his section 1: "Preserve the previous strategy documents as historical records"; a path |
| AGENTS.md | 91 | (none) | **Necessity before development** (owner, 2026-12-23, his authorization section 4, his words): | plain pointer: heading for his section 4 (auth. line 55) |
| AGENTS.md | 93 | (none) | > Every development assignment must establish: | his words, authorization section 4, line 57 |
| AGENTS.md | 95 | (none) | > - The existing owner requirement. | his words, authorization section 4, line 59 |
| AGENTS.md | 96 | (none) | > - What TFM already provides. | his words, authorization section 4, line 60 |
| AGENTS.md | 97 | (none) | > - The exact remaining operational gap. | his words, authorization section 4, line 61 |
| AGENTS.md | 98 | (none) | > - Why configuration or reuse is insufficient. | his words, authorization section 4, line 62 |
| AGENTS.md | 99 | (none) | > - The smallest sufficient action. | his words, authorization section 4, line 63 |
| AGENTS.md | 101 | (none) | > No agent or advisor may introduce a new gate, mandatory wait, authority mechanism or definition of success without my explicit approval. | his words, authorization section 4, line 65 |
| AGENTS.md | 103 | (none) | > This applies equally to Alpha and Beta. | his words, authorization section 4, line 67 |
| AGENTS.md | 105 | (none) | **Measure of progress** (owner, 2026-12-23, his authorization section 6, his words): | plain pointer: heading for his section 6 (auth. line 83) |
| AGENTS.md | 107 | (none) | > Our dominant measure of progress is now: | his words, authorization section 6, line 85 |
| AGENTS.md | 109 | (none) | > **How much closer is TFM to operating and learning independently?** | his words, authorization section 6, line 87 |
| AGENTS.md | 111 | (none) | > Report operational blockers eliminated, unnecessary work prevented, existing components integrated and remaining acceptance requirements. | his words, authorization section 6, line 89 |
| AGENTS.md | 113 | (none) | > Commits, test counts, agent utilization and review rounds are supporting evidence—not the objective. | his words, authorization section 6, line 91 |
| AGENTS.md | 115 | (none) | **The four roles** (four of the rows of section 3 of the workflow layout, the four sessions; section 3 has the rest, and their full duties are there): | plain pointer: names the workflow layout section 3 and says which of its six rows are carried (Advisor, Lead, Finisher, Launcher) and that the Michael and Team Beta rows are there (s726a, NIT-1) |
| AGENTS.md | 117 | (none) | \| Role \| Primary responsibility \| Delivers \| Does not do \| | Beta's words, owner-approved: workflow layout section 3, line 53 |
| AGENTS.md | 118 | (none) | \|---\|---\|---\|---\| | Beta's words, owner-approved: workflow layout section 3, line 54 |
| AGENTS.md | 119 | (none) | \| **Advisor** \| Decide which necessary work should proceed and in what order \| Scoped orders, resolved dependencies, one consolidated owner report \| Run terminals, agents, commits, pushes or landings; invent new requirements \| | Beta's words, owner-approved: workflow layout section 3, line 56 |
| AGENTS.md | 120 | (none) | \| **Lead** \| Own technical execution and independent review coordination \| Reviewed implementation packages, clear technical dispositions, canonical repository records \| Duplicate Finisher proofs, compete with its staging, or exceed delegated authority \| | Beta's words, owner-approved: workflow layout section 3, line 57 |
| AGENTS.md | 121 | (none) | \| **Finisher** \| Turn reviewed work into verified, ready-to-land changes \| Proof records, staging, precise owner landing commands, post-land verification \| Redesign features, launch independent implementation efforts, or execute landings \| | Beta's words, owner-approved: workflow layout section 3, line 58 |
| AGENTS.md | 122 | (none) | \| **Launcher** \| Allocate existing compute and agent slots to ready work \| Actual launches, resource-safe scheduling, Kamrui proof support \| Invent work to fill slots, change technical scope, or override host limits \| | Beta's words, owner-approved: workflow layout section 3, line 59 |
| AGENTS.md | 124 | (none) | **Resource allocation** (owner, 2026-12-23, his authorization section 3, his words): | plain pointer: his own section title, "## 3. Resource allocation" (auth. line 43), in the form of the other two headings (s726a, GAP-1) |
| AGENTS.md | 126 | (none) | > The objective is no longer to keep every available agent occupied. | his words, authorization section 3, line 45 |
| AGENTS.md | 128 | (none) | > Allocate resources according to the actual bottlenecks preventing M1 completion. | his words, authorization section 3, line 47 |
| AGENTS.md | 130 | (none) | > Prioritize finishing, integration, independent attacks, proofs and landings when these constrain progress. | his words, authorization section 3, line 49 |
| AGENTS.md | 132 | (none) | > Reduce avoidable re-pinning, conflicting assignments, duplicated implementations and communication delays. | his words, authorization section 3, line 51 |
| AGENTS.md | 134 | (none) | > Existing machine limits and authorization boundaries remain in force unless I explicitly change them. | his words, authorization section 3, line 53 |
| AGENTS.md | 136 | (none) | The workflow layout he approved, section 1: "An unused agent slot is not a defect when no necessary, independent assignment is ready." | Beta's words, owner-approved: workflow layout section 1, line 19, by sed (brief point 3e) |

## The other added lines of the diff (not in the two rule files)

| File | Line | Old text | New text | From |
|---|---|---|---|---|
| docs/BETA_FOUR_TRACK_STRATEGY_v1_2_20261209.md | 1 | (none) | > **HISTORICAL.** Superseded as the governing execution strategy by v1.4a on 2026-12-23 (owner authorization of that date): `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md` and `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md`. | his section 1: "Preserve the previous strategy documents as historical records"; unchanged from r1 |
| docs/TODO_CONSOLIDATED.md | 5 | (none) | the new "**Brought current 2026-12-23 at this commit**" line (text in the diff) | the landing record; r1's line with "Row B156 got its landing hash `665e8b4`. No other row changes." replaced by "No row changes." (row B156 is not changed in r2) |
| docs/TODO_CONSOLIDATED.md | 233 | (none) | the section 0 line "Governing execution strategy of 2026-12-23 (owner; his words and his authorization in …)" (text in the diff) | the landing record; r1's line with "signed" taken out |

The two Beta documents are new files copied unchanged from the owner's copies; they add no sentence of the set.
