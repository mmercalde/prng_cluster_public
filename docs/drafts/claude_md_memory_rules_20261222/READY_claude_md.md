# READY: CLAUDE.md, the machine memory rules (docs only)

Base: bf44bc37190fe2c2b8111a131bdbf52ca0936a53 (main). Prepared by s578a. Nothing committed, staged or pushed.
Proof and scratch folder locations: none for this part (no tests run). Session scratch `/home/michael/s578a_scratch/` holds only Part A's run and the search logs; remove at landing.

## Prior record

Searches run (tracked tree at bf44bc3; output of 1 in `prior_record_search.log`, this folder):

1. `git grep -n -i -E "MemoryMax|systemd-run|capjob|tfm_proofs|hl-recorder|solar agent|memory limit|free memory|two Gemini|one Gemini job|second agent" -- docs/PROJECT_FILE_CATALOG.md "docs/TB_RULING_*" "docs/TB_RULING_REQUEST_*" "docs/PROPOSAL_*" "docs/CHAPTER_*" "docs/*_AUDIT.md" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/ CLAUDE.md AGENTS.md` (run after the edit, so the CLAUDE.md hits are the new lines).
2. `git grep -n -i -E "kamrui.*(memory|MemoryMax|limit)|machine rules|memory rule" -- docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`.
3. `grep -n -E "^#|Kamrui|SER8|ser8|Gemini|every core|side by side|in parallel|one agent|memory|Memory" CLAUDE.md` (where machine rules live).
4. The ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF, git-ignored; read on VM101, 5018 lines, sha256 `e12704ad2f1247baa21fc66c530e6c88d8cd304ed6cf1593f1de72f3b6cd104d` at the time of reading; it is still being appended) grepped for each ruled sentence to give RF line numbers. The input copy `rulings/RULING_1735.txt` matches RF:4869-4881 line for line.

Documents found:

- `docs/TODO_CONSOLIDATED.md:392`, row B130: an earlier VM101 memory rule (2026-12-10, after VM101 ran out of memory): "about 24 test processes in total across all agents, split by the lead in each brief, 6 GB kept free" (RF:249-251; `~/tfm_worktrees/_briefs/20261210/MEMORY_RULE.txt`). **ALREADY RECORDED.** The 2026-12-22 VM101 rules (RF:4517, 4828, 4952) are narrower. No ruling found says the B130 rule is replaced. Not changed here; see "Contradictions".
- `docs/TODO_CONSOLIDATED.md:216`: standing rulings of 2026-12-14: "Agent hosts during a VM101 proof are SER8 and the Kamrui only"; "No machine is shut down or powered off (Kamrui, rigs, SER8, Zeus) without the owner's explicit authorization". Related, not memory; not changed.
- `docs/drafts/b167_landing_prep_20261222/PROOF_RECORD.md:7`: a SER8 proof clone under `~/tfm_proofs/` (practice matches the rule).
- No tracked document records the Kamrui scope rule, the SER8 cap, `capjob.sh`, or two Gemini jobs.
- CLAUDE.md before this edit: no Kamrui or SER8 entry in §3 topology; the Kamrui and SER8 appear only in the base-sha rule (line 362) and the ser8 web terminal (§2).

Labels:

- Kamrui rule (5:35 PM and the numbers of 7:04 PM): **NEW** in a tracked file.
- SER8 rules: **NEW** in a tracked file.
- VM101 agent rule (6:03 PM) and the 4 GB-to-spare start rule (5:16 PM point 6): **NEW** in a tracked file. They sit beside the B130 rule (**ALREADY RECORDED**).
- Two Gemini jobs at once: **CHANGES A RULING** (the owner's own 2026-12-21 5:47 PM "one Gemini job at a time"). The owner made that change himself at 7:16 PM, so the ruling exists. This edit only records it.

Not searched: the host apart from the RF file and the inputs, the Kamrui and SER8 (no ssh; `~/tfm_proofs/capjob.sh` and the stop script were not seen), SER8 archives, the private repository, project files outside the repository, the handoff (project documents), `ADVISOR_TO_LEAD`.

## Where it goes

A new section `## 3a. Memory rules per machine (owner rulings, 2026-12-22)` right after §3 Network topology (the machine section) and before §4. 29 added lines, nothing removed. `claude_md.diff` is `git diff -- CLAUDE.md` on bf44bc3. `git diff --check`: clean.

## Each added sentence and the ruling it rests on

RF line numbers are of the ruling file as read above.

| Added text (CLAUDE.md §3a) | Rests on |
|---|---|
| "Word for word, with the approval lines, in ... (RF)." | Where the rulings are kept (CLAUDE.md §1 rule 8). |
| Kamrui: the quote "Standing rule for Kamrui: ... Don't raise the limit yourself." | Owner 2026-12-22 5:35 PM, his words, RF:4869-4879 (`RULING_1735.txt`). The last sentence of his message ("Record this wherever your rules for Kamrui live so future sessions follow it.") is the instruction this edit follows, so it is left out of the quote. |
| "The numbers now ...: `MemoryMax=4G` per job" | 7:04 PM block point 1, RF:4993; owner approval 7:03 PM, RF:4987 (`RULING_1904.txt:1,7`). |
| "at most four test jobs at a time across proof and agents" | 7:04 PM point 2, RF:4994. |
| "a new job starts only with 6 GB available at that moment" | 7:04 PM point 3, RF:4995. |
| "jobs already running keep the limit they started under and count in the four" | 7:04 PM point 4, RF:4996: "Jobs already running keep the limit they started under; they are not restarted for this. The count of four includes them." |
| "they replace 8G, "a few" and the earlier 8 GB start line" | 7:04 PM points 1-3 ("was 8G", "was three", "was 8 GB"); 6:01 PM point 3a, RF:4951. |
| "A job killed at the limit is told to the owner at once, in one line with the file name and the peak" | Owner 5:35 PM "tell me"; 5:40 PM block point 5, RF:4904: "A kill by the limit goes to the owner in one line at once, with the file name and the peak." Approval 5:42 PM (`RULING_1740.txt:23`). |
| "That file may be rerun on VM101 alone, and the record says so; never on the Kamrui with a higher limit" | 5:40 PM point 5, RF:4904: "It is not rerun with a higher limit anywhere on the Kamrui; it may be rerun on VM101, alone, and the record says so." 7:04 PM point 5, RF:4997. |
| SER8: "proofs run only in a fresh clone under `~/tfm_proofs/`" | 2:08 PM block point 1, RF:4608: "Run it on SER8 in a fresh clone of main under `~/tfm_proofs/` (never under the owner's Codex work, never in session `ser8` or port 7681 ...)". Owner approval 2:06 PM. |
| "at most two jobs at a time, never two training suites together" | 4:55 PM block point 1, RF:4806: "rerun with at most two jobs at a time, and never two training suites together"; 5:16 PM point 2, RF:4824, calls it "the two-job limit". |
| "a cap of 6 GB per job, through `~/tfm_proofs/capjob.sh`" | 5:16 PM point 3, RF:4825: "The cap: 6 GB per job on SER8"; 5:40 PM point 1, RF:4900: "SER8 keeps its 6 GB cap and `capjob.sh`." Owner approval 5:12 PM. |
| "a file that needs more does not run on SER8" | 5:16 PM point 3, RF:4825. |
| "at least 6 GB kept free for the owner's own use" | 4:55 PM point 2, RF:4807: "keep at least 6 GB free for the owner's own use". |
| "proof jobs at the lowest priority and first to be killed; one stop script; a time limit on every ssh and scp" | 5:16 PM point 1, RF:4823: "proof jobs at the lowest priority and first to be killed; one stop script; time limits on every ssh and scp." |
| "free memory stated before a proof starts" | 4:55 PM point 2, RF:4807: "before a proof starts there, state free memory". |
| VM101: the quotes "a second agent may run while no proof job is running there"; "When a proof is running on VM101, it goes back to one agent, and a read-only one may stay. State free memory before each agent launch." | Updated 5:58 PM block point 3b (6:01 PM), RF:4952; owner approval 6:03 PM, RF:4946 (`RULING_1803.txt:3,9`). Owner's answer: "#2 yes". |
| "it widens "one proof and one agent there at a time"" | 1:40 PM block point 7, RF:4517: "Memory rule on VM101 stands: one proof and one agent there at a time". |
| "Before a proof job starts, free memory is stated, and a job whose measured peak does not fit with 4 GB to spare does not start" | 5:16 PM point 6, RF:4828: "The same limits apply on the Kamrui and VM101 from now: state free memory before a proof job starts, and do not start a job whose measured peak does not fit with 4 GB to spare." The 5:40 PM block replaced only "the Kamrui half" of it (RF:4900), so the VM101 half stands. |
| "Two Gemini jobs at once are allowed ... it replaces "one Gemini job at a time" of 2026-12-21 5:47 PM" | 7:04 PM point 10, RF:5006 (`RULING_1916.txt:5`): "This replaces "one job at a time" from his 12-21 5:47 PM ruling; everything else in that ruling stays". Owner 7:16 PM: "do it" / "all ten points including point 10". |
| "each has its own run folder and its own worktree" | Point 10a, RF:5007. |
| "the quota is read before each launch and stated as "used" and "left"" | Point 10c, RF:5009. |

## Where the brief's list and the ruling text differ (the ruling text wins)

1. **Kamrui limit, 8G vs 4G.** The owner's 5:35 PM words say `MemoryMax=8G`. The 7:04 PM block, approved by him at 7:03 PM, set `MemoryMax=4G` and says "His 5:35 PM rule stays in every other word" (RF:4991). Both are recorded: his words quoted as given, the numbers marked as replacing them.
2. **"never raised by an agent".** His words are "Don't raise the limit yourself." The 7:04 PM block says "the limit is never raised by the lead" (RF:4991); the 5:40 PM block point 3 extends the rule to agents (RF:4902). CLAUDE.md quotes his words; it does not add "by an agent".
3. **The path `~/tfm_proofs/capjob.sh`.** The rulings name `capjob.sh` (RF:4900, RF:4920, RF:4961) and `~/tfm_proofs/` (RF:4608), but no ruling gives the path `~/tfm_proofs/capjob.sh`. The path comes from the lead's brief. s578a did not check it (no ssh). The lead confirms it, or changes the text to "`capjob.sh`".
4. **SER8 "at most two jobs at a time".** The 4:55 PM block, where these words are, is an advisor STANDING-RULE block ("counts without an approval line"); the words there are for B119's rerun. The 5:16 PM block, which the owner approved at 5:12 PM, treats "the two-job limit" as standing (RF:4824). The 6 GB-free line (4:55 PM point 2) is likewise from the standing-rule block, given after the owner's own 4:52 PM instruction ("rerun it later with fewer jobs at a time"). Recorded under "owner ruling ... 5:12 PM" for that reason.
5. **VM101 "one agent while a proof job runs there (a read-only one may stay)".** The ruling's words: "When a proof is running on VM101, it goes back to one agent, and a read-only one may stay." It can be read as one agent plus a read-only one. CLAUDE.md quotes the words and does not decide.
6. **Added beyond the brief's list:** the VM101 4 GB-to-spare start rule (5:16 PM point 6, VM101 half, RF:4828). It is ruled for VM101 and was not replaced there.

## Ruling lines not added (the lead's call)

Short, ruled and about the same machines, but outside the brief's list, so left out to keep the edit small:
- 5:40 PM point 3 (RF:4902) and 6:01 PM point 3a (RF:4951): Kamrui agent briefs say each test command runs under the scope, "one test file at a time" per agent, and a kill is reported as STOPPED-MEMORY.
- 1:40 PM point 2 (RF:4512): "One proof per machine, never two on one machine".
- 2:08 PM point 4 (RF:4611): SER8 runs one proof at a time, never while the owner's Codex session is working there, and no proof whose tests need a GPU, the real dataset or VM101's host name.
- 5:16 PM point 4 (RF:4826): the 7 GB control before the first SER8 proof (a one-time check, done per RF:4920).
- 7:04 PM point 10b (RF:5008): the one-time check that the Gemini launcher and gate hold two runs at once.

## Contradictions: CLAUDE.md text the new section is in tension with (quoted, not changed)

- **CLAUDE.md:367-370 (before the edit; now 396-399):** "Use every core (owner rule, 2026-11-29). Proofs, test runs and agent work run side by side whenever the work splits: a proof runs its suite list in parallel lanes, each lane in its own clone; an agent runs its suites side by side in separate folders. One suite at a time on one core breaks this rule." The Kamrui cap (four test jobs across proof and agents), SER8 (two jobs) and the Kamrui "one test file at a time per agent" (RF:4902, not added) limit this. The owner's rulings of 2026-12-22 are the later ones.
- **CLAUDE.md:341-342 (now 370-371), proof routine item 1:** "run in NEW only, using every core." Same tension.
- **CLAUDE.md:333-335 (now 362-364):** "Use agents in parallel whenever the work splits ... A single agent is the exception and needs a one-line reason." VM101 goes back to one agent while a proof runs there.
- **CLAUDE.md:379-390 (now 408-419), Gemini section:** "an occasional second reviewer"; "Only through `scripts/gemini_relay.py`"; "Never run it without Michael's yes for that item. The request must quote his approval."; "Gemini writes no code that lands."; "Keep it occasional." The new line allows two Gemini build jobs at once. These Gemini lines were already out of step before this edit: the 2026-12-21 5:48 PM block (approved 5:47 PM) made Gemini "a regular build slot" that the lead launches "without asking", and Gemini-built packages land after a Claude attack, Beta and the owner. Not changed here; rewriting that section is the owner's call.
- **Row B130 (`docs/TODO_CONSOLIDATED.md:392`):** the 2026-12-10 VM101 rule "about 24 test processes in total across all agents ... 6 GB kept free". Not in CLAUDE.md, so nothing in CLAUDE.md contradicts it; the new VM101 lines are stricter. Whether B130's rule still stands is for the owner.

## Files

- `claude_md.diff`: `git diff -- CLAUDE.md` (CLAUDE.md only).
- `landing_paths.txt`, `todo_row.txt`, `prior_record_search.log`.
- `SHA256SUMS`: every other file here, and CLAUDE.md as edited.

Note for the lead: the same worktree also holds Part A's test change (`tests/test_attack_s514a.py`). The two landings are separate; each `landing_paths.txt` lists only its own paths.

Stopped on: nothing. The CLAUDE.md edit is ready. The to-do line is left to the lead. Point 3 above (the `capjob.sh` path) needs the lead's check before landing.
