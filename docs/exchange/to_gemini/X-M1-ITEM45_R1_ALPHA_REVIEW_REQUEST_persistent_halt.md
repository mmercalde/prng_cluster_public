# X-M1-ITEM45 R1 - Alpha review request to Gemini: a WATCHER stop that a reboot does not clear (M1 item 45; row B97)

Drafted by one Team Alpha agent (Claude, task s767a), 2026-12-24. It wrote none of the code under review. Codex built the package (last fix round lg45, on lf45); Claude agents attacked it (l039a on the round before, l056a on lg45: "Ready for review: yes"). Gemini reviews it in Beta's place, under the owner's yes quoted under "Request".

## Prior record

**Searches run**, 2026-12-24, all on main `16b1e35c5f96b47183c636a2ac045a73233a0820`:

- S1 `git grep -nE '\bB97\b|item 45\b|ITEM45|agent_halt|TFM_WATCHER_HALT|WATCHER_HALT_RUNBOOK|clear-halt|durable halt|\(45\)' HEAD -- CLAUDE.md AGENTS.md docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md 'docs/TEAM_BETA_*'` (`docs/TB_RULING_*` also covers `docs/TB_RULING_REQUEST_*`). Read: row B97 (`docs/TODO_CONSOLIDATED.md:394`), the v1.4a strategy `:49`, `:67`, `:96`; `AGENTS.md:195` (never create a halt file at a live path), as one line; Chapter 12 `:755-765`, `:791`, `:831`, `:1391`, as the matched lines only. The other hits (Chapter 10 and its audit, Chapter 12 audit `:47-134`, the Chapter 13 progress note, an LLM-router proposal, to-do `:100`, `:211`, `:381`) name the old halt or `--clear-halt` in older contexts; read as one line each, none decides this package. No hit in `CLAUDE.md`, the catalog, `docs/TB_RULING_*`, `docs/BACKLOG.md` or `docs/LEADS.md`.
- S2 `/bin/grep -n -i 'halt' docs/CHAPTER_13_AUDIT.md`: `:54`, `:118-119`, `:171`, `:314`, `:328`. They record Chapter 13's own halt checks at older lines; none decides where the WATCHER stop lives.
- S3 the same pattern with `git grep -l` over `docs/exchange`: 7 files (Beta threads X-0000, X-PWC-STAGE4, X-RELAY-CHECK, X-ITEM7-LANE1). **Not read** beyond their names.
- S4 `git grep -nE 'item 45|item45|ITEM45|B97|halt' HEAD -- docs/exchange/GEMINI_LEDGER.md docs/exchange/to_gemini docs/exchange/from_gemini`: no hit. No earlier Gemini review of item 45 is recorded.
- S5 `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:189` (VM101 Gemini gate: one job at a time, 120,000-byte prompt limit, no overlap with an active proof) and `:192` (quoted under "Request"). Read.
- S6 `scripts/owner_land.py:84-87` (hand-landed files) and `scripts/gate12_parity_gate.py:174-185` (`GOVERNED_FILES`). Read.
- `docs/exchange/GEMINI_RELAY_PROTOCOL.md` sections 2 and 3; `CLAUDE.md` (this session's operating contract).
- The builder's and the last attacker's prior records are in the records folder (`READY_lg45.md` and `ATTACK_l056a.md`, first sections).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:394` (row B97) | The halt flag at `/tmp/agent_halt` is wiped by any reboot (run06r1b, 2026-12-06). Owner 2026-12-09 08:46: "the halt flag moves to a path that survives a reboot. Work: WATCHER code, Beta before commit, owner hand-lands." Owner 2026-12-06: clearing the flag is the lead's job, each clear logged. OPEN |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:67`, `:96` | Track 5: "Persistent halt path (45)"; item 58 (restart unit) waits on 45 |
| `AGENTS.md:195` | No halt file is created at a live path |
| `docs/CHAPTER_12_WATCHER_AGENT.md:791`, `:1391` | The one-line `--clear-halt --run-pipeline` form (attack NIT 1) |

**Labels**

| Item | Label |
|---|---|
| A stop that survives a reboot, cleared only by a person | ALREADY RECORDED (row B97) |
| Review by Gemini in Beta's place; row B97 says "Beta before commit" | ALREADY RECORDED (workflow layout `:192`, owner-approved 2026-12-23); row B97's wording is older and not changed here |
| The four limits under "Owed limits" | ALREADY RECORDED (`ATTACK_l056a.md`, "What is left"; `READY_lg45.md`, "READY"); NEW to the master list |
| The attack's 8 GAPs and 4 NITs | ALREADY RECORDED (`ATTACK_l056a.md`); NEW to the master list |
| Two files hash differently on this base (B119) | NEW (measured by s767a) |
| The code under review | NEW |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs and their hosts, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted as item 19's request and the lead's brief give it, not read by the drafting agent), the 7 exchange files of S3 beyond their names, the brief of item 45, the first attack, l039a's report and probes, every probe and output of l056a, the builder's scratch (`/tmp/lg45.g2BLhv`), the deployed service settings and the host's filesystems.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items; **item 45 was not one of them.** The advisor, not the owner, widened it on 2026-12-23 3:48 PM, under the owner's delegation, to every M1 item with a checked brief and no builder. The owner was told and could overturn it. **The advisor, not the owner, named item 45.**
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT: the stop that WATCHER and Gate 12 obey (row B97: "Beta before commit"). Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `36c0a3b2cd6ee8789cc7208d7c1de34379e16c2d`** (main). The request was written on `16b1e35`; since then landed: M1 item 20 (`496fa25`) and M1 item 6, first part (`36c0a3b`, `scripts/stage_release.py`). Measured by the lead: of the 12 files only `chapter_13_orchestrator.py` changed (item 20: the previous result is saved in one step and under a lock); the package applies on it with its one hunk moved by 2 lines, and the line numbers and the sha256 of that file below are those of this copy. Where the text below says `16b1e35`, it holds here except for that file. This review copy is a clone of main's head when the lead builds it; the build script refuses any other base and checks the sha256 of every file below.
- The package (`package_lg45.diff`) was built on `c7f34e3ba1830764c59b691a24e822f14e24f060` (`READY_lg45.md`, "Prior record"). The last attack (l056a) ran on `684a012`, the next commit.
- Measured by the drafting agent with `git apply --check -v --whitespace=error-all` in a `git archive 16b1e35` tree: **all 40 hunks of the 12 files apply, none failed.** 28 apply in place. 12 moved: `agents/watcher_agent.py` hunks 6 to 16 by 30 lines, `tests/test_why_report_flags.py` hunk 1 by 32 lines. No text refit.
- Why they moved: of the four commits after `684a012`, only `6f70b93` (row B119, Step 5's fold count) touches the 12 files. It adds 30 lines to `agents/watcher_agent.py` (in `run_step`, after line 2680 of main) and 47 lines to `tests/test_why_report_flags.py` (a pin of its own block, `B119_RUN_STEP_LINES`, at `:46-77`, and a step in `test_argv_builders_unchanged` that removes that block before the other undo steps, `:1344-1358` of this copy). `231006a`, `c33d31d` and `16b1e35` touch none of the 12.
- So, on `16b1e35`, **10 files hash exactly as `READY_lg45.md` lists them; 2 do not.** The drafting agent rebuilt the READY's two files (main `684a012` plus the package) and compared: each differs from this copy only by B119's lines.
- **No test has been run on this base**, by anyone, and nobody has run anything on these two files as they stand here. See "Proof".

### Files under review (after the package is applied)

Line numbers in this request are those of this copy. In `agents/watcher_agent.py`, from line 2681 on, they are 30 more than in the READY and the attack (attack `:4427` is `:4457` here, `:5399` is `:5429`, `:5420` is `:5450`). In every other file they equal the READY's and the attacker's.

| File | Lines (main) | Package (+/-, hunks) | sha256 in this copy |
|---|---|---|---|
| `agents/safety/kill_switch.py` | 609 (378) | +272 −41, 6 | `dea13a6d04c620fc6a157f2364867999248c7abce5fed6e55c69173f30a193ef` |
| `agents/walk_forward_gate_io.py` | 1058 (1054) | +13 −9, 5 | `47ad8eb24b56fca46d9e4f957d954d75977437b5c9cd00379b0e1bbfbbe69553` |
| `agents/watcher_agent.py` **(hand-landed)** | 5769 (5697) | +116 −44, 16 | `2e5cf0e305bce125a2a6025e3e24258da9be2440a9902ab0da1aed201b0d6b0b` (READY: `71be8570…`, before B119) |
| `agents/watcher_dispatch.py` | 1020 (1012) | +8 −0, 1 | `3b07490f6bb8eb497e8380743c32404523d9c25506f425facd3463e6e1874dda` |
| `agents/watcher_loop.py` | 2218 (2211) | +7 −0, 1 | `fe94eff43b289b33c8d207c1a301336e3deedc01833b7c4aca2b62b4059cceda` |
| `chapter_13_orchestrator.py` | 1539 (1532) | +8 −1, 1 | `7274dd5575e99f145ce0de62a6146ae72de9f3cff1e31f129b67ed447bada0b1` (READY: `02af16ea`, before item 20) |
| `gate12_launch.sh` **(hand-landed)** | 537 (523) | +16 −2, 2 | `e86463d27baefdeb22dd8c9aaaabaa10cd3ca926d9de7bfda8a2473ba3894aa2` |
| `tests/test_gate12_cleantree_admission.py` | 1256 (1247) | +12 −3, 3 | `b8984adc8f09440be59a619cf199e71a91469f50e9b64cca7286ccd8d613b36b` |
| `tests/test_watcher_b109_loopback.py` | 2434 (2434) | +2 −2, 2 | `8b33ea0143d63954f56fa4359d348e1d8898f9ae15e08cdfee3fe332efd3c885` |
| `tests/test_why_report_flags.py` | 1682 (1413) | +270 −1, 1 | `83e46fcf1af8cc3803205494a994c7e76e8c2f312f0dd809cc0435e17e8ea639` (READY: `7d65bde9…`, before B119) |
| `docs/WATCHER_HALT_RUNBOOK.md` | 61 (new) | +61, 1 | `3bcd15afa57030a35b54c751b4c4bb183fa96340fa3053954f1cfb71defb05f3` |
| `tests/test_watcher_halt_persistence.py` | 778 (new) | +778, 1 | `3b2f070dc7e633ed1f35e6f7f2d438cf88e30da79cfaf26d3d087902191ecb6e` |

**Landed by hand:** `agents/watcher_agent.py` and `gate12_launch.sh` are in `HAND_LANDED_FILES` (`scripts/owner_land.py:86`); the owner lands them himself. None of the 12 is in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`).

Records, in `docs/drafts/item45_gemini_r1_20261224/`:

| File | What it is | sha256 |
|---|---|---|
| `package_lg45.diff` | The package as built and last attacked, against `c7f34e3`; applies on this base as above. Read this first | `64ac182113cd1b30033999a7dff5659d701c59086a509c7f872edc8cec779ebb` |
| `READY_lg45.md` | The builder's report, last fix round (Codex, lg45) | `10e926c375d25958c6f1d52440272779e61ed4042e8a6513a7180e5a37294f00` |
| `ATTACK_l056a.md` | Attack on lg45 (Claude agent l056a) | `d6d75cbc637d595153a8453f1cf803c41ce28446645813e64b40163bb290f5f2` |

Sizes, against the relay's 120,000-byte prompt limit (workflow layout `:189`): this request is under 23,500 bytes, the package diff 94,246; the two together under 118,000. With `READY_lg45.md` (15,330) and `ATTACK_l056a.md` (22,238) the four come to about 155,000; the relay's prompt does not carry them, they are files in the copy.

The delta since lf45, the earlier attacks, every probe and its output, and the builder's scratch are not in this copy. Please reach your own answers from the code first; the attack report is one reader's opinion.

## What is built

- **One setting, `TFM_WATCHER_HALT_PATH`, unset by default.** Unset, every reader and writer uses the old flag `/tmp/agent_halt` as main does (`agents/safety/kill_switch.py:22`, `:32-37`, `_legacy_mode` `:53-56`). Set, it must be an absolute path outside `/tmp`, `/run` and `/dev/shm`, also through a link (`:23`, `_halt_paths` `:40-51`); the new path is the lasting flag and the old flag still blocks while it stands.
- **A second setting, `TFM_WATCHER_HALT_LEGACY`.** Only the value `off` acts, and only with the path set: an old flag found then still blocks and is reported as found after the cutover (`:147-150`).
- **Set** (`create_halt_file`, `:506-525`): takes over the old flag's reason on first set, writes the flag first and syncs (`_publish`, from `:167`), then looks once more and reports failure if the flag is gone (`:520-522`). A failed set holds the process (`_unconfirmed`). No lock.
- **Clear** (`clear_halt_file`, `:527-558`): checks both paths, removes the old flag first, syncs, puts the flag back with its reason if a sync fails, and reports a flag that came back. `clear_halt()` and the by-file clear lift only the old flag.
- **Lookups:** a path that cannot be read or checked counts as a stop, with one alert per new problem through `/usr/local/bin/cluster_notify.sh` (`:59-65`, `:126-131`).
- **Readers changed to read both paths:** WATCHER (`agents/watcher_agent.py` config default `:482`, `_safety_ok` `:4097-4102`, `_write_shared_halt` `:4104`, the CLI from `:5264`, `__main__` `:5768`), dispatch (`agents/watcher_dispatch.py:101-112`), the loop (`agents/watcher_loop.py:1243-1249`), the walk-forward gate (`agents/walk_forward_gate_io.py:40`, `:49-50`, `:740-741`, `:761-768`, `:896`), Chapter 13 (`chapter_13_orchestrator.py:266-278`).
- **CLI with the setting on:** `--clear-halt` must stand alone (`agents/watcher_agent.py:5429`); a failed `--halt` or `--clear-halt` prints one line and exits 1 (`:5450-5452`, also with nothing set).
- **Gate 12** (`gate12_launch.sh:82-95`): refuses before it prepares or launches anything while a stop stands; its later WATCHER launch no longer passes `--clear-halt` (`:479-480`).
- **Runbook** `docs/WATCHER_HALT_RUNBOOK.md`: cutover, migration, check, clear and resume, recovery of a missing, read-only, unlistable or wrongly set folder, roll-back.

## What is not built

- **The lasting path itself.** Choosing it, the folder, and setting the variable for every service and the operator shell are the owner's cutover (runbook "Prepare the cutover"). Until then nothing changes on a reboot.
- A set/clear lock (cut, `READY_lg45.md` cut table). The derived Stage 4 launcher's refit and row B173 (named in READY, not here). Service unit files (item 58).

## Proof

Nobody has run a test on the base `36c0a3b` or on `16b1e35`. CPU only, one test file at a time, synthetic fixtures under a temporary folder; the real `/tmp/agent_halt` was not touched.

| Run | Who, on which base | Result |
|---|---|---|
| `tests/test_watcher_halt_persistence.py` | builder, `c7f34e3`: tests before fixes, then final | 12 failed 47 passed; then 59 passed |
| same file | l056a, `684a012`, under `/tmp`, `/var/tmp`, a path with a space | 59 passed each |
| `tests/test_why_report_flags.py -k argv_builders_unchanged` | builder, `c7f34e3` | 1 passed, 31 deselected (before B119; not run with B119's step) |
| 29 more test files (safety, loop lane A 30, B109 219, flag_model_binding 60, walk-forward gate files, others) | l056a, `684a012` | green |
| `tests/test_loop_wiring.py`; `tests/test_gate12_cleantree_admission.py` | l056a, both trees | red on both with the same names (5: host name; 11 cases need a folder not on that machine) |
| Nothing set: 1,430 command lines, 1,852 runs per tree; 18 entry points × 6 flag states | l056a | 1,548 runs equal, 304 differ by one sentence; 621 of 648 fields equal, 27 differ, all in named rows |
| Set/clear races: 150-round trials; 1,200 rounds with starts spread over 5 ms; 300 rounds with the clear killed | builder; l056a | see GAP 1 |
| Planted faults | l056a | 22 of 25 new caught; 30 of the 31 of l039a caught |

Peak memory: 994 MB (l056a). Not run by anyone: `test_stage4_miner_launch.py`, `test_beta_relay.py`, `test_s172_run4_routing_patch.py`, `test_why_report_auto.py`, `test_step1_search_record_stage1.py`, `test_io_apply.py`, the landing proof on `docs/PROOF_CORE_LIST.md`, a host power cycle, the deployed filesystem, and anything on `16b1e35`.

## Owed limits

Each read by the drafting agent at its line in this copy:

1. **With nothing set, Chapter 13 now loads WATCHER's module at its first stop check** (`chapter_13_orchestrator.py:269`). The attacker measured 608 modules instead of 383, one more log line, about 250 ms once. If that import fails, the check raises where main answered; from source the daemon then logs "Daemon error" and waits: it stops grading draws, it does not run past a stop. The READY does not name it.
2. **Gate 12's start script no longer clears a stop; a person does it first.** Main launches WATCHER with `--clear-halt --run-pipeline` (main `gate12_launch.sh:466`); the package refuses at `:82-95` and drops `--clear-halt` (`:479-480`). This changes main with nothing set. The owner lands it knowing this.
3. **Until the owner picks the lasting path, a reboot still clears every stop, as today** (`agents/safety/kill_switch.py:22`, `:36-37`). With nothing set, `--halt` now says "A reboot can clear this legacy halt." (`agents/watcher_agent.py:5448`); `create_halt()`, an escalation and B109's stop do not.
4. **One very narrow moment** (READY, "READY"): a clear that removes the flag after the setter's last look (`kill_switch.py:520`) and before its message leaves a set told as confirmed and gone. The attacker timed it at 9 µs median, 46 µs at most in 200, not hit in 1,200 rounds. The runbook asks to pause writers during a clear; with that, it cannot happen.

## The attack's eight gaps, in the attacker's sense

`ATTACK_l056a.md`, "GAP" and "What is left":

1. **A clear already running can remove a stop just told as set.** 1,200 rounds: flag gone before the set returned 43 on main, 0 here; clear began before the set returned and removed the flag after it, 29 on main, 80 here. No message says a newer stop was lifted. On purpose (no lock); state.
2. **Chapter 13 loads WATCHER with nothing set** (limit 1). Accident; state it in the READY.
3. **A reason that cannot be read is lost when the clear fails**: put back empty; the stop stands (`kill_switch.py:540`, `:549`). Accident; state.
4. **Failed clear on a disk that goes read-only at that moment**: no flag is left and a fresh process runs; the person is told FAILED and to keep services stopped (`:549-552`). On purpose; state.
5. **Read-only state folder**: a stop set by a machine is told as failed and stands nowhere; a restarted service runs; the old place is not tried (`:506`). On purpose; state.
6. **Two settings**: a shell with another path is told "Durable halt confirmed" and the service runs; a shell without the setting loses its stop at a reboot (`kill_switch.py:585`, `watcher_agent.py:5427`). On purpose; one value for all at the cutover.
7. **Tests**: 3 of 25 new faults not caught (put-back folder never synced; nothing-set text printed too; unlistable folder accepted); 6 caught only by the copied text in `test_why_report_flags.py`. Accident; state.
8. **Carried over**: an alert at each restart (720 an hour at one restart every 5 s), a second stop's reason dropped, Gate 12 with nothing set hides the reason (`kill_switch.py:126`, `:139`, `:167`). On purpose; state.

NITs (attacker): 1, the combined clear's refusal gives no module command, and Chapter 12 `:791`, `:1391` show the refused form; 2, the runbook's "set the stop again" does not say to use the logged reason; 3, `test_gate12_cleantree_admission.py` is red on both trees (above); 4, a taken `.quarantine` name moves nothing with exit 0.

## Scope

In scope: what changes with nothing set; whether any program that looks at a stop can miss, clear or read as absent one that stands; whether a program can start or go on while one stands; whether a stop can stand that nobody can see or clear; the open gaps as fix-or-limit questions; whether the tests compare what they say. All of it can be answered by reading.

Out of scope: the choice of path and the cutover (owner); the host, its filesystems and power-cycle behaviour; the notifier script; the Stage 4 launcher and B173; service units (item 58); B119's own lines; the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This change governs when WATCHER and Gate 12 stop. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. With nothing set, what acts?** `kill_switch.py:32-56`, `:134-150`, `:506-512`, `:527-531`; `agents/watcher_agent.py:2268-2310`, `:4097-4110`, `:5264`, `:5427-5452`, `:5767-5768`; `chapter_13_orchestrator.py:266-278`; `gate12_launch.sh:82-95` and `:479-480`; the hunks in dispatch, loop and the walk-forward gate. Beyond the four differences the attack names (Gate 12, failed CLI line and exit, reboot sentence, Chapter 13), can any output, exit code, file or launch differ from main? Out of scope: the setting on.

**Q2. Can a stop be missed, cleared or read as absent by any program that looks at one?** Storage errors (read-only, unlistable, missing folder, sync failure), links (old flag linked to the new, a folder linked into `/tmp`), a race at start (a stop written while a reader starts or between `probe_halt`'s two looks). `kill_switch.py:40-51`, `:112-157`, `:167-193`, `:506-558`, and each reader listed under "What is built". Out of scope: the host's filesystem guarantees.

**Q3. Can a program start or go on while a stop stands?** WATCHER's run loop (`agents/watcher_agent.py:4455-4460`; the stop between check and start is as on main), Gate 12 (`gate12_launch.sh:82-95` and `:479-480`), the loop, dispatch, the walk-forward gate and Chapter 13. Also the `--clear-halt` forms with the setting on (`:5429`) and by file (`:5768`). Out of scope: the Stage 4 launcher, service units.

**Q4. Can a stop stand that nobody can see or clear?** A reason put back empty (GAP 3), a stop at another path (GAP 6), `TFM_WATCHER_HALT_LEGACY=off` (`kill_switch.py:147-150`), `--status` (`agents/watcher_agent.py:5470-5474`), `probe_halt`'s message, and the runbook's check, clear and quarantine steps (`docs/WATCHER_HALT_RUNBOOK.md`). Out of scope: wording that changes no action.

**Q5. Each gap left open: fix before landing, or limit?** One answer per item: GAP 1 to GAP 8 above, NIT 1 to NIT 4, and owed limits 1 to 4. Is any of them a behaviour, not a wording, that a reader or a person would act on wrongly once the setting is on? Out of scope: the design of a fix.

**Q6. Do the tests compare what they say they compare?** `tests/test_watcher_halt_persistence.py` (whole file); `tests/test_why_report_flags.py::test_argv_builders_unchanged` (`:1341` on), with the package's `B97_HUNKS` and `_b97_undo` (`:1065-1328`) now run after B119's step (`:1344-1358`), a combination nobody has run; `tests/test_gate12_cleantree_admission.py` (W-ADMISSION-FIRST; changed lines `:462-472`, `:898-899`, `:920-921`); `tests/test_watcher_b109_loopback.py:2262`, `:2274`. Does any assertion pass whatever the code does? Which of GAP 7's missed faults matters most? Out of scope: the attacks' probes, not in this copy.
