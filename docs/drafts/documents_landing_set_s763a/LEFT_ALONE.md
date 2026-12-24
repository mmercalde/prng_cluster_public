# Left alone, documents set s763a (base `6f70b93`; from set l030a, base `53e23ae`)

Line numbers below are re-read at `6f70b93`. Where a line moved since `53e23ae`, the old number is given as "was".

## A. For the advisor (5 open; A6 closed by this set)

| # | Where | What | Why it is left |
|---|---|---|---|
| A1 | `CLAUDE.md:475` (was `:467`; part 2) | The owner's words of 2026-12-07 themselves are **not found** in `ruling/` (the copy starts 2026-12-09). What is there: owner 2026-12-19 10:11 AM, RF:2441, "4. Gemini may build (my 12-7 ruling)."; and the owner-approved block of 2026-12-21 5:48 PM, RF:4221, "every package gets a Claude attack, then Beta, then the owner's landing". Part 2 uses those two. The 12-07 words are recorded in `docs/TODO_CONSOLIDATED.md:850` (was `:832`) as "lets do it" (owner 2026-12-07 14:14, file `OWNER_RULING_gemini_coder_20261207.txt`, not in the inputs). | The brief says: if not in the copy, leave the line for the advisor. Part 2 is prepared so the advisor can take it or leave it out. |
| A2 | "row 51" of the brief | No row 51 in `docs/TODO_CONSOLIDATED.md` holds the declared test. The only to-do row is B215 (`:502`, was `:488`), which names M1 item 51. The `9b2fe33` commit message says "its to-do row and row 51 follow with B156"; the B156 landing added only B215. Row 51 is most likely the M1 list in a project document outside the repository. | Not in the repository; not searched. |
| A3 | `docs/TODO_CONSOLIDATED.md:755` (was `:737` at `53e23ae`, `:727` at `494a78e`) | Open row: "rrig6600c runs Python 3.10.12 against 3.10.4 on the other two; a `pip freeze` diff across the three CTs settles it". The owner's 5:29 PM words ("rig-660c is a clone of all the others -no difference") bear on it. | Changing an open row's status is the advisor's call; and part 4 must touch as few to-do lines as possible. |
| A4 | `CLAUDE.md` section 3a, VM101 line (`:269-275`) | The 10:27 AM ruling also raised VM101: "two agents while a proof runs, if 8 GB is available" (RF:5432, the advisor's question; owner "yes- ..." RF:5434). | The brief says leave SER8's and VM101's lines alone. |
| A5 | `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:950-955` | A dated note "*Added 2026-11-11: that sentence is a point-in-time record. The boot-selector model is now encoded in code ...*" follows the rig note that part 1 rewrites; after part 1, "that sentence" no longer points at the dual-boot sentence. | Dated note (history inside a living chapter). Delete it or leave it: the advisor's choice. |
| A6 | `docs/TFM_SCORE.md` | **CLOSED in s763a.** The page is now in the inputs (`page/TFM_SCORE_20261223.md`, 4,488 bytes, sha256 `ac2d18f0...d57b`, checked) and lands byte for byte as `docs/TFM_SCORE.md`. Parts 4 and 5 link to that name. | Done. |

## B. Program source and config, for a later code landing (part 1)

Not touched (program source, a config read by code, and a script). Lines at base `53e23ae` are the same as at `494a78e` (no change to these files between the two).

| File | Lines | Stale words |
|---|---|---|
| `rig_profiles_config.json` | 4 | "Every machine in the cluster is a boot-selector ... it boots bare Ubuntu on its original address, OR Proxmox" |
| `rig_profiles_config.json` | 9 | "When the rigs are booted back to their default bare-metal target, flip this one value" |
| `rig_profiles_config.json` | 25 | "not itself a boot-selector target in this table" |
| `rig_profiles_config.json` | 37 | "under either boot target" |
| `scripts/launch_fleet_manual.sh` | 27-33 | "the boot-selector join table"; "If the rigs are booted back to bare metal, flip the profile" |
| `window_optimizer.py` | 2185-2191 | `--rig-profile` help: "Every machine is a boot-selector: bare Ubuntu on its original address, or Proxmox" |

`distributed_config.json` keeps its addresses on purpose (brief; `CLAUDE.md` §3).

## C. Living documents left as they are, with the reason

| File:line | Reason |
|---|---|
| `docs/S172_INFRASTRUCTURE_INTERFACE_v1_0.md:26` | The row states what `distributed_config.json` holds (`.120`/`.154`/`.162`), which is still true; the note under it (part 1) says these are old entries. |
| `docs/TODO_CONSOLIDATED.md:846` (row "Node watchdog", was `:828`, `:818`) | Already carries the 2026-12-09 correction ("the constraint 'a rebooted rig returns as Ubuntu' is stale"). |
| `docs/TODO_CONSOLIDATED.md` `:960`, row "rrig6600c throughput deficit weighting" (was `:942`, `:932`) | To-do row; kept to the fewest to-do lines (brief, part 4). Advisor may close it with A3. |
| `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6.md:80,288,362,652` | "counted test" there is the owner's release rule of 2026-11-26 (a counted test from a date he picks), not the withdrawn declared test; a dated revision of instructions. |
| `docs/LEADS.md:795` | "Counted test, 2026-11-23" is a dated lead record (history). |
| `CLAUDE.md:176-181` (section 0, `.127` FROZEN FALLBACK) | `CLAUDE.md` §3 keeps section 0 unchanged on purpose; the `.127` question is the owner's (wording list, "What the clone could not settle"). |
| `CLAUDE.md` "Gemini reviews" lines on "occasional second reviewer" and "Keep it occasional" | These are about the review route, which the 12-07 ruling left unchanged (`docs/TODO_CONSOLIDATED.md:850`, "the relay review role is unchanged"). |
| `docs/TFM_DECLARED_TEST.md` body | Kept as history under its new top line (part 5). |

## D. History, not touched (brief: dated handoffs, reports, reviews, drafts, exchange files, session logs)

- Every entry under "HISTORY" in the wording list (`~/l030a_inputs/rig/RIG_BOOT_WORDING.md:458-1346`, 360 lines), including `docs/RUNBOOK_NETCONSOLE_REARM.md:61-62` (a "Was:" note inside a correction) and `docs/PROJECT_FILE_CATALOG.md:601` (a catalog entry describing a dated instruction file).
- Declared-test history: `docs/exchange/to_beta/X-DECLARED-TEST_R1/R2/R3_*`, `docs/exchange/from_beta/X-DECLARED-TEST_R3_BETA_REVIEW.md`, and the other exchange files that name the declared test (`X-M1-ITEM21_R1`, `X-SELFPLAY-DESIGN_R2`, `X-U34B-DESIGN_R2`, `X-E2E-GRADE_R1`, `X-ITEM7-PLAN_R2`, `X-FETCH-TRANSPORT_R3`, `X-U34B-DESIGN_R3`, `X-B137-DEAD-RIG_R2`).
- `docs/OWNER_RECORDS_20261123.md:11` (dated owner record).

## E. Part 6: other sentences in living documents that order a nightly run (listed, not changed)

Search (base `6f70b93`): `/bin/grep -rn -i -E 'nightly|unattended' CLAUDE.md AGENTS.md docs/*.md`, then lines from `docs/drafts/`, `docs/exchange/`, handoffs and reports dropped; and the same with `'full proof|full-proof'`. `AGENTS.md`: no hit. The two places part 6 changes (`CLAUDE.md:430-431`, `docs/PROOF_CORE_LIST.md:5-6`) are not repeated here.

| # | File:line | Words (quoted) | Why it is left |
|---|---|---|---|
| E1 | `docs/TODO_CONSOLIDATED.md:247` | "(3) **Full proof = a nightly unattended run on main** (nohup, CPU only), not tied to landings; a new red there is traced to its landing and fixed forward." | The record of the owner's standing ruling of 2026-12-15 18:00 as he gave it. The brief says change none. The lead may want a dated note after it naming the 2026-12-16 ruling. |
| E2 | `docs/TODO_CONSOLIDATED.md:247` (same paragraph) | "Design of the BASE cache and the nightly run: Codex design note + one Claude attack round (owner 18:00 item c)." | Same record. It names a design, it does not by itself start a run. |
| E3 | `docs/TODO_CONSOLIDATED.md:449` (row B159, status cell) | "[2026-12-15 18:00: \"full proof\" here now means the 18:00 routine: targeted proof at landing, nightly full proof on main.]" | An open row's dated status note. Changing it is the advisor's call. |

Hits that do not order a nightly proof run (read, not counted): `docs/BETA_PROGRESS_REVIEW_20261210.md:37`, `docs/CHAPTER_13_AUDIT.md:185`, `docs/CHAPTER_13_LIVE_FEEDBACK_LOOP.md:1418`, `docs/CLAUDE_CODE_INSTRUCTIONS_STEP1_RERUN_POLICY_STAGE_A_20261113.md:96`, `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:20`, `docs/TFM_DECLARED_TEST.md:31`, `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:57,330`, `docs/TODO_CONSOLIDATED.md:754,846`, `docs/TODO_MASTER_S120.md:72` and the S122/S125b/S126/S127 copies, `docs/TODO_PHASE7_WATCHER_INTEGRATION_REVISED_v3.md:299`, `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:85` ("the existing measured targeted/full proof policy", no schedule named). These are about the loop or WATCHER running unattended, or about soak tests, not about a nightly suite run.

## F. Part 6 wording choice (for the lead)

`CLAUDE.md:430` keeps its label and its two non-schedule facts: `3. **Full proof** (nohup, CPU only, not tied to landings): ` and then the brief's sentence word for word. Only the words "= a nightly unattended run on main" are gone. If the lead wants the item to be the brief's sentence alone, delete the label and the parenthesis. `docs/PROOF_CORE_LIST.md:5-6` keeps "There is no full-proof trigger here." and puts the brief's sentence after it as its own sentence. `CLAUDE.md` asks that any pasted Project-instructions copy be updated with it (parts 2, 3 and 6).
