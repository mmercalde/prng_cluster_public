## Prior record

This READY is s777a's, brought up to date by s799a (2026-12-24) on `ebb6f68` with items 25 and 7 under it and the two tests of cx-lw45 added. Each changed sentence, old and new: `CHANGES_s799a.md`.

**Searches run by s799a** (worktree HEAD `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`; first command `git rev-parse --short=7 HEAD` printed `ebb6f68`):

- T1 `git grep -c -E '\bB97\b|item 45\b|ITEM45|TFM_WATCHER_HALT|WATCHER_HALT_RUNBOOK|durable halt|\(45\)|lw45|l093a|test_stage4_miner_launch|test_why_report_auto' HEAD -- CLAUDE.md AGENTS.md docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md 'docs/TEAM_BETA_*'`: the v1.4a strategy 2 (`:67`, `:96`, as in s777a); `docs/TODO_CONSOLIDATED.md` 4 (`:112`, `:394`, `:402` row B97, which s777a found at `:108`, `:390`, `:398`; and `:413` row B108). Row B108, read in full: `tests/test_why_report_auto.py` once sent real Telegram messages; DONE, landed `c265d3c` (gate `W2.no_real_sender`).
- T2 `git grep -l -E 'ITEM45|item 45\b|TFM_WATCHER_HALT|item45|lw45|l093a' HEAD -- docs/exchange docs/drafts`: no hit. Neither X-M1-ITEM45, its records, s777a's set nor lw45 is on main.
- T3 `git log --oneline d563a51..HEAD` (3 commits: `4128f4f` U4, `e221909` X-M1-ITEM17, `ebb6f68` item 49) and `git diff --stat d563a51 HEAD` on the 12 paths of item 45, lw45's three, `docs/exchange/` and the to-do: only the to-do and four X-M1-ITEM17 files in `docs/exchange/` (none of this set's). `docs/exchange/GEMINI_LEDGER.md`, `scripts/owner_land.py`, `scripts/gate12_parity_gate.py`: unchanged (`git diff --quiet`, exit 0).
- T4 `git grep -n -iE 'round A\b' HEAD -- docs/TODO_CONSOLIDATED.md 'docs/TEAM_BETA_*'`: strategy `:43` ("Kamrui — round A attack (34)") and `:74` ("B109 critical path: round A/B, ..."); the to-do does not name it.
- T5 the inputs (`~/s799a_inputs`, 18 files, `sha256sum -c --quiet SHA256SUMS_lead` exit 0): s777a's set (`set/`), item 25's and item 7's packages, `package_lw45.diff`, `READY_lw45.md` and their sums.

| Item raised by s799a | Label |
|---|---|
| Item 45 lands behind items 25 and 7 (M1 item 45 requirement, one stop flag for all) | ALREADY RECORDED (the brief); measured here: it applies |
| The two corrected tests and the recorded patch go in the same commit (advisor, 2026-12-24 1:38 PM) | ALREADY RECORDED (the brief; `READY_lw45.md`); NEW to the repository |
| Two of item 45's sums change because items 25 and 7 stand under it | NEW (measured here) |
| lw45 applies on that tree with no offset and gives READY_lw45's three sums | NEW on `ebb6f68` (READY_lw45 measured it on `4128f4f` with items 25 and 45, not item 7) |
| lw45 is refused by `--whitespace=error-all` and applies with git's default | ALREADY RECORDED (`READY_lw45.md`, "Package") |
| Items 25 and 7 add two test files that name item 45's changed paths | NEW (measured here) |
| `tests/test_why_report_auto.py` sends no real message | ALREADY RECORDED (row B108, DONE `c265d3c`; READY_lw45 "the sender guard passed") |
| Round A's change to `gate12_launch.sh` turns the Stage 4 test's pinned sum red | ALREADY RECORDED (`READY_lw45.md` point 6, "Next launcher landing"); restated |
| Anything that changes a ruling | none |

**Not searched by s799a:** the same as s777a below, and also: the builder's proof logs (`/tmp/lw45-proof`, not given), the READYs and records of items 25 and 7 (only their packages given), l093a's reading (not yet written), the packages of round A and item 24.

### Earlier searches (s777a, on `d563a51`), kept as written

**Searches run** (task s777a, 2026-12-24, worktree HEAD `d563a51`):

- S1 `git grep -c -E '\bB97\b|item 45\b|ITEM45|TFM_WATCHER_HALT|WATCHER_HALT_RUNBOOK|durable halt|\(45\)' HEAD -- CLAUDE.md AGENTS.md docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md 'docs/TEAM_BETA_*'` (`TB_RULING_*` also covers `TB_RULING_REQUEST_*`): 2 lines in the v1.4a strategy (`:67` "Persistent halt path (45)", `:96` item 58 waits on 45), 3 in `docs/TODO_CONSOLIDATED.md` (`:108` the 2026-12-09 08:46 top line, `:390` row B89, `:398` row B97). Read: row B97 in full; the other four as one line each. No hit in `CLAUDE.md`, `AGENTS.md`, the catalog, the rulings, proposals, chapters, audits, `docs/BACKLOG.md`, `docs/LEADS.md`.
- S2 `git grep -l -E 'ITEM45|item 45\b|TFM_WATCHER_HALT|item45' HEAD -- docs/exchange docs/drafts`: no hit. **Neither X-M1-ITEM45 nor its records folder is on main yet.**
- S3 `docs/exchange/GEMINI_LEDGER.md` on HEAD, last rows: X-M1-ITEM25 (08:52) and X-M1-ITEM19 (10:38), both landed in `d563a51`.
- S4 `scripts/owner_land.py:84-92`, `:536-551` and `scripts/gate12_parity_gate.py:174-185`: which paths the script refuses.
- S5 `docs/drafts/item25_gemini_r1_20261224/package_lg25.diff` and `docs/drafts/item19_gemini_r1_20261224/package_a_lf19.diff` (on main): which files they change. `docs/drafts/b119_landing_set_20261223/PROOF_LIST_B119.md`: forms and machine notes reused in the proof list.
- S6 row B224 (`docs/TODO_CONSOLIDATED.md`, "B224 /"), read in full: its last sentence names Chapter 13's halt checks.
- S7 the inputs (`~/s777a_inputs`, 14 files, `sha256sum -c --quiet SHA256SUMS_lead` exit 0): `READY_lg45.md`, `ATTACK_l056a.md`, `package_lg45.diff`, `delta_since_lf45.diff`, `suites.out`, the Gemini request, review, ledger line and build script, and item 19's landing set as the form.

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:398` (row B97) | The flag at `/tmp/agent_halt` is wiped by any reboot (run06r1b). Owner 2026-12-09 08:46: "the halt flag moves to a path that survives a reboot. Work: WATCHER code, Beta before commit, owner hand-lands." Owner 2026-12-06: clearing is the lead's job, each clear logged. OPEN (NEW) |
| v1.4a strategy `:67`, `:96` | Track 5, "Persistent halt path (45)"; item 58 (service unit) resolves 45 first |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` (quoted in the request) | "Codex-built code receives independent Claude attack and Gemini review (not Beta)" |
| `READY_lg45.md` (records folder) | Builder's report, fix round 2: limits, the unset differences table |
| `ATTACK_l056a.md` (records folder) | BREAK 0, GAP 8, NIT 4; "Ready for review: yes" |
| `exchange/from_gemini/X-M1-ITEM45_R1_GEMINI_REVIEW.md` (in this set, not on main yet) | Q1, Q3, Q4, Q5 NO OBJECTION; Q2 OBJECTION, THEORETICAL; Q6 NEEDS EVIDENCE |
| row B224 | Chapter 13's halt checks use `exists()`, so a storage error reads as "no halt" (on main, not placed) |

**Labels**

| Item | Label |
|---|---|
| A stop that survives a reboot, cleared only by a person | ALREADY RECORDED (row B97) |
| Review by Gemini in Beta's place | ALREADY RECORDED (workflow layout `:192`; request "Request" (a)-(c)); row B97's "Beta before commit" is older and stays readable; this set adds the route to the row (`todo_edit.diff`). CHANGES A RULING: no, the owner approved the route (2026-12-23 10:31 AM, quoted in the request); the advisor named item 45 |
| Owed limits 1-4, GAP 1-8, NIT 1-4 | ALREADY RECORDED (`ATTACK_l056a.md`; request "Owed limits"); NEW to the master list (row B97's note) |
| Gemini Q2 | NEW to the repository; stated as a limit by the advisor (2026-12-24 11:20 AM, from the brief) |
| Gemini's findings 1, 3-6 | NEW (to the repository) |
| Package applies on `d563a51` with offsets only; two files hash differently from READY_lg45 | ALREADY RECORDED (request "Base commit", on `36c0a3b`); measured again here |
| Item 25's package changes two of the same files | NEW (measured here) |
| Chapter 13's halt check with the setting on no longer reads one storage error as "no halt" (B224's halt part) | NEW, by reading `chapter_13_orchestrator.py:271-275`; not measured |
| Anything that changes a ruling | none |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs and their hosts, the private repository, `logs/` (the owner's ruling file; the advisor's 10:39 AM and 11:20 AM lines are taken from the brief, not read), project files outside the repository, every probe and log of the builder and both attacks (only `suites.out` given), l039a's report, the packages of U4, item 49, item 7, round A and item 24 (not given, not on main), the deployed service settings and the host's filesystems.

## What lands

**Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`** (main, the M1 item 49 landing), with item 25 (`package_i25_on_item20.diff`) and then item 7 (`package_i7_on_item25.diff`) landed before this set. The set's earlier base was `d563a51` (s777a). Proof and scratch folders: none left (s799a's `/tmp/s799a.*` trees removed at the end of the job).

**M1 item 45** (row B97): an opt-in setting, `TFM_WATCHER_HALT_PATH`, names a lasting halt flag. Set, every program that obeys the WATCHER stop obeys that flag and the old `/tmp/agent_halt` both, and only the module command run alone lifts the lasting flag. Unset (the default, and how it lands), every program uses `/tmp/agent_halt` as main does, with four differences (below). **Nothing becomes lasting until the owner's cutover.**

The same commit carries two tests that item 45's change made untrue, and one recorded patch, as corrected by Codex in cx-lw45 (`package_lw45.diff`, `READY_lw45.md`; advisor, 2026-12-24 1:38 PM): see "The two tests" below.

`package_i45_land.diff` is lg45's `package_lg45.diff` byte for byte (sha256 `64ac1821…`). On a `git archive ebb6f68` tree with item 25's and then item 7's package applied, `git apply --check -v --whitespace=error-all` passes: 40 hunks, no fuzz, no text refit. 13 hunks land at an offset: `agents/watcher_agent.py` hunks 6-16 by +30 lines (B119, `6f70b93`), `chapter_13_orchestrator.py` hunk 1 by +8 (item 20, `496fa25`, +2; items 25 and 7 together +6), `tests/test_why_report_flags.py` hunk 1 by +32 (B119). On `d563a51` alone the Chapter 13 offset was +2. After `git apply`:

| Changed file | sha256 after the package (on `ebb6f68` with items 25 and 7) | Same as READY_lg45? |
|---|---|---|
| `agents/safety/kill_switch.py` | `dea13a6d04c620fc6a157f2364867999248c7abce5fed6e55c69173f30a193ef` | yes |
| `agents/walk_forward_gate_io.py` | `47ad8eb24b56fca46d9e4f957d954d75977437b5c9cd00379b0e1bbfbbe69553` | yes |
| `agents/watcher_agent.py` **(by hand)** | `2e5cf0e305bce125a2a6025e3e24258da9be2440a9902ab0da1aed201b0d6b0b` | no: B119's 30 lines |
| `agents/watcher_dispatch.py` | `5f3548c67ef02e471afe555486376abdf1e4753b038a623b347cb2d4388a5170` | no: item 25's lines (s777a on `d563a51`: `3b07490f6bb8eb497e8380743c32404523d9c25506f425facd3463e6e1874dda`, equal to READY_lg45) |
| `agents/watcher_loop.py` | `fe94eff43b289b33c8d207c1a301336e3deedc01833b7c4aca2b62b4059cceda` | yes |
| `chapter_13_orchestrator.py` | `f2dccc03deed308c87103e77ba12c33953ae0f4b553dc98ebd0ecf4277252319` | no: item 20's, item 25's and item 7's lines (s777a on `d563a51`: `7274dd5575e99f145ce0de62a6146ae72de9f3cff1e31f129b67ed447bada0b1`) |
| `gate12_launch.sh` **(by hand)** | `e86463d27baefdeb22dd8c9aaaabaa10cd3ca926d9de7bfda8a2473ba3894aa2` | yes |
| `tests/test_gate12_cleantree_admission.py` | `b8984adc8f09440be59a619cf199e71a91469f50e9b64cca7286ccd8d613b36b` | yes |
| `tests/test_watcher_b109_loopback.py` | `8b33ea0143d63954f56fa4359d348e1d8898f9ae15e08cdfee3fe332efd3c885` | yes |
| `tests/test_why_report_flags.py` | `83e46fcf1af8cc3803205494a994c7e76e8c2f312f0dd809cc0435e17e8ea639` | no: B119's lines |
| `docs/WATCHER_HALT_RUNBOOK.md` (new) | `3bcd15afa57030a35b54c751b4c4bb183fa96340fa3053954f1cfb71defb05f3` | yes |
| `tests/test_watcher_halt_persistence.py` (new) | `3b2f070dc7e633ed1f35e6f7f2d438cf88e30da79cfaf26d3d087902191ecb6e` | yes |

Ten of the 12 equal the hashes the Gemini request lists for `36c0a3b`; on `d563a51` all 12 did (s777a). `agents/watcher_dispatch.py` and `chapter_13_orchestrator.py` now also hold item 25's and item 7's lines, and no hunk of item 45 overlaps them: item 45 alone on a `git archive ebb6f68` tree gives s777a's two hashes (`3b07490f…`, `7274dd55…`). So item 45's lines that Gemini read are the lines that land; the four files that differ from READY_lg45 differ only by B119's, item 20's, item 25's and item 7's lines.

Then `package_lw45.diff` on the same tree: `git apply --check -v` passes with no offset and no fuzz. With `--whitespace=error-all` it is refused, for one added blank context line encoded as a space (line 21 of the diff; `READY_lw45.md`, "Package"), so it is applied with git's default, which warns and exits 0. `bash -n gate12_launch.sh` exits 0 on the result. After `git apply`:

| Changed file (lw45) | sha256 after both packages (on `ebb6f68` with items 25 and 7) | Same as READY_lw45? |
|---|---|---|
| `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff` | `132e65b8abee9eb0e011814fd766884b2209e6966638cea71f21fb17054eb5d9` | yes |
| `tests/test_stage4_miner_launch.py` | `8026a691405995f5c8b0036df9733feaa97617ae8bbda80a7a9289a1cf15c15c` | yes |
| `tests/test_why_report_auto.py` | `bf5771e6482084e0fb943805609c4c0e9fa53ed774c22a69dd183f22de9d378e` | yes |

**Commits since the package's base `c7f34e3` that touched one of its files** (`git log c7f34e3..HEAD -- <the 12 paths>`): `6f70b93` (B119: `agents/watcher_agent.py`, `tests/test_why_report_flags.py`) and `496fa25` (M1 item 20: `chapter_13_orchestrator.py`). No other. The three commits after `d563a51` (`4128f4f` U4, `e221909` X-M1-ITEM17, `ebb6f68` item 49) change none of the 12 paths and none of lw45's three.

Line numbers in the next sections and in the Gemini table are on the `d563a51` package tree, as s777a read them. With items 25 and 7 under it, `chapter_13_orchestrator.py` moves by +6 at the stop check (`:269` is `:275`), by +37 at `:704` (`:741`) and by +48 at `:1501-1502` (`:1549-1550`); `agents/watcher_dispatch.py` moves by +52 from `:521` on (`:564` is `:616`). The other files' lines are unchanged.

### The four differences with nothing set (from `READY_lg45.md` and the attack, re-read at the lines)

1. Gate 12 refuses before it prepares or launches anything while `/tmp/agent_halt` stands, and no longer passes `--clear-halt` to WATCHER (`gate12_launch.sh:82-95`, `:480`). Main cleared the flag and ran. **A person now clears first.**
2. A failed `--halt` or `--clear-halt` prints one line and exits 1 (main: a Python error) (`agents/watcher_agent.py:5450-5452`).
3. `--halt` adds "A reboot can clear this legacy halt." (`:5448`).
4. Chapter 13 imports `agents.safety.kill_switch` at its first stop check (`chapter_13_orchestrator.py:269`), which through `agents/__init__.py:32` loads all of WATCHER's module (attack GAP 2: 608 modules instead of 383, one more log line, about 250 ms once). If that import fails, the check raises and the daemon stops grading draws; it does not run past a stop.

## Who built, attacked and read

- **Built:** Codex, item 45 package, fix round 2 of 2 cx-lg45 (on lf45), base `c7f34e3`.
- **Attacked:** Claude agents l039a (round before) and l056a (lg45, on `684a012`): BREAK 0, GAP 8, NIT 4, "Ready for review: yes".
- **Read:** Gemini in Beta's place, X-M1-ITEM45 R1, 2026-12-24 11:09 AM, on `36c0a3b` plus the package: Q1, Q3, Q4, Q5 NO OBJECTION; Q2 OBJECTION, THEORETICAL; Q6 NEEDS EVIDENCE. Not binding; holds nothing. Owner approval quoted in the request: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list". The advisor, not the owner, named item 45 for this route (request "Request" (b)); the package went to Gemini in Beta's place (advisor, 2026-12-24 10:39 AM). Row B97 says "Beta before commit"; Beta has not reviewed this package.
- **The two tests (lw45):** built by Codex, cx-lw45, on `4128f4f` with items 25 and 45 applied (not item 7). Read by a Claude agent that wrote neither test, l093a; its result goes in the one marked place under "READY" below.
- **Nobody has run a test on `36c0a3b`, `d563a51` or `ebb6f68` with this package.** cx-lw45 ran only the two test files it changed, on `4128f4f` with items 25 and 45 (`READY_lw45.md`, "Whole-file runs"). The landing proof (`PROOF_LIST_i45.md`) is the first run on this base, and it is the answer to Gemini's Q6.

## The two tests (cx-lw45)

`package_lw45.diff` changes three paths and nothing else: `tests/test_stage4_miner_launch.py`, the recorded launcher diff it applies, `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff`, and `tests/test_why_report_auto.py`. No production line changes. From `READY_lw45.md` and the diff, read in the tree above.

**`tests/test_stage4_miner_launch.py` and its recorded launcher diff.**

- *Before:* the test built the Stage 4 launcher by applying the recorded diff to `gate12_launch.sh` as git HEAD held it, and checked the result. The recorded diff's step 4 took `--clear-halt` out of the WATCHER line (`-... --clear-halt --run-pipeline`, `+... --run-pipeline`) and added the Stage 4 settings block after `source ~/venvs/torch/bin/activate`. The halt flag was a stand-in, named in a stand-in `agents/safety/kill_switch.py` in the test's scratch tree; P10 asserted that a standing flag stops the launcher and is left in place.
- *Why item 45 made that untrue:* item 45 changes `gate12_launch.sh` itself. It adds a shared stop check after `source ...activate` and before anything is prepared, and it takes `--clear-halt` out of the WATCHER line (`gate12_launch.sh:82-95`, `:480`). The recorded diff no longer fits the launcher it is applied to: with items 25 and 45 the original test gave 12 of 24 (`READY_lw45.md`, run table, `red-stage4.log`).
- *Now:* the recorded diff is refitted to the launcher after item 45: its first hunk is split into the directory change and the settings block, which now comes after the shared stop check; the step 4 and last hunks move down 14 lines; the WATCHER line without `--clear-halt` is context, no longer a change. The test compares the whole launcher to the reviewed bytes after item 45 (`BASE_SHA256`, `tests/test_stage4_miner_launch.py:43`, checked at `:67`) instead of git HEAD, and asks for an exact patch with no fuzz. A new check P11 sets `TFM_WATCHER_HALT_PATH` to a lasting flag in its scratch folder, with only that flag standing, and asserts the launcher's own stop check refuses with exit 1 and the original reason before the settings block, and leaves the flag; with no flag it reaches the settings block. P10 stays. Each run gets a new scratch folder, and the live staging path is compared as text. Builder's runs: 25 of 25 with items 25 and 45; 12 of 25 with item 25 alone.

**`tests/test_why_report_auto.py`.**

- *Before:* its check `W2.installed_hook` started the installed WATCHER in a small driver, which took WATCHER's safety module from an archived scratch copy, with a stand-in for names the copy lacked.
- *Why item 45 made that untrue:* item 45's WATCHER imports names that only item 45's `agents/safety/kill_switch.py` has (`agents/watcher_agent.py:247`: `configured_halt`, `default_halt_path`, `probe_halt`, `RESTART_HOLD`). With the archived copy, the installed check failed and its planted fault was not caught (19 of 24, 16 of 21 faults killed, `READY_lw45.md`, `red-why.log`).
- *Now:* the driver loads the real `agents/safety/kill_switch.py` that sits beside the tested policies, under its own module name, and removes `TFM_WATCHER_HALT_PATH` and `TFM_WATCHER_HALT_LEGACY` from its environment, so the test's own fake stop stays local. The archived replay checks keep the scratch copy. The check's markers, policy, behaviour, control and planted-fault criteria are unchanged. Builder's runs: the installed check passed and its planted faults were caught on both trees (items 25 and 45; item 25 alone), 20 of 24, 17 of 21; the file as a whole stays red (limits below).

## Stated limits

### Owed limits 1 to 4 (the Gemini request, "Owed limits")

1. With nothing set, Chapter 13 loads WATCHER's whole module at its first stop check, and if that import fails Chapter 13 stops grading draws where main went on (`chapter_13_orchestrator.py:269`).
2. Gate 12's start script no longer clears a stop: while `/tmp/agent_halt` stands it refuses to start, so a person must clear the stop and log it first (`gate12_launch.sh:82-95`, `:480`); this changes main with nothing set, and the owner lands it knowing this.
3. Until the owner picks the lasting path, a reboot still clears every stop, as today; only `--halt` says so, and `create_halt()`, an escalation and B109's stop do not (`agents/safety/kill_switch.py:22`, `:36-37`; `agents/watcher_agent.py:5448`).
4. A clear that removes the flag in the few microseconds between the setter's last look (`kill_switch.py:521`) and its message leaves a stop told as confirmed that is gone; the attack timed that window at 9 µs median, 46 µs at most, and never hit it in 1,200 rounds, and the runbook's rule to pause writers during a clear rules it out.

### The attack's GAPs 1 to 8 (`ATTACK_l056a.md`, "GAP")

1. A clear that started before a set finished can remove the new flag after the setter has printed "Durable halt confirmed", and nothing tells either person (1,200 rounds: 80 such cases with the package, 29 on main); there is no lock, and the runbook asks to pause writers during a clear (`kill_switch.py:520-522`, `:527-558`).
2. With nothing set, Chapter 13 now loads all of WATCHER at its first stop check (owed limit 1), which the builder's READY did not name.
3. If a clear fails at its sync and the flag's reason could not be read (not UTF-8, or not readable for this user), the flag is put back empty; the stop still stands, only its text is lost (`kill_switch.py:540`, `:549`).
4. If the disk turns read-only in the middle of a clear, the flag is already gone and cannot be put back, so a freshly started process runs; the person is told FAILED and to keep services stopped (`kill_switch.py:549-552`).
5. If the state folder is read-only, a stop set by a machine is reported as failed and is written nowhere, and the old `/tmp` place is not tried, so a restarted service runs (`kill_switch.py:506-525`).
6. A shell set to another path writes a stop the services never see while being told "Durable halt confirmed", and a shell with no setting writes `/tmp/agent_halt`, which a reboot wipes (`kill_switch.py:585`, `agents/watcher_agent.py:5427`); the cure is one value for every service and shell at the cutover.
7. Three of 25 new planted faults are not caught (put-back folder never synced, the legacy-only text printed with nothing set, an unlistable folder accepted), and six nothing-set behaviours are pinned only by copied source text in `tests/test_why_report_flags.py`.
8. Carried over and stated: one alert per restart for a standing lookup problem (720 an hour at a restart every 5 seconds), a second stop keeps the first reason, and Gate 12 with nothing set prints "Manual halt requested" instead of the flag's text (`kill_switch.py:126-131`, `:171-175`, `:81-82` with `:139`).

NITs, for completeness: the combined clear's refusal gives no module command and Chapter 12 `:791`, `:1391` still show the refused one-line form (NIT 1); the runbook's "set the stop again" does not say to reuse the logged reason (NIT 2); `tests/test_gate12_cleantree_admission.py` is red on both trees off VM101 (NIT 3); a taken `.quarantine` name makes `mv` move nothing with exit 0, and the runbook's recheck still refuses (NIT 4).

### The two tests' limits (from `READY_lw45.md`, as they stand)

1. The whole of `tests/test_why_report_auto.py` has not been seen green. Three synthetic model-runner checks and `W2.owner_patch` were red before and after cx-lw45, on both trees; their children stop on `ModuleNotFoundError: No module named 'optuna'`. Four runner planted faults could not be counted, since their clean checks were already red.
2. The builder ran on `4128f4f` with items 25 and 45 and without item 7, not on `ebb6f68`. Nobody has run either file with all of items 25, 7 and 45.
3. `package_lw45.diff` is refused by `git apply --whitespace=error-all` (one added blank context line encoded as a space); it applies with git's default, which warns.
4. The Stage 4 session runbook still holds the old derived-script hash literals (`docs/drafts/pwc_backup_stage4_v1/SESSION_RUNBOOK.md:326`, `:363`); the derived script after the refit has sha256 `3169d5531be4ae11eb6fe6eb8a72d66e72626c32677b10d9929e6475f0bbac5f` (`READY_lw45.md`, "Runbook"). That file is not in this commit.
5. `tests/test_stage4_miner_launch.py` pins the whole of `gate12_launch.sh` after item 45 (`:43`). Any later change to the launcher turns its first check red until that sum and the recorded diff are refitted ("Landing order" below).
6. The builder could not use the user memory cap; it used a 6,000,000,000-byte address-space wrapper, peak 590,356,480 bytes. The runbook's launcher paths outside the clone and the project's external proof helper were not checked. Its logs are in `/tmp/lw45-proof` on the builder's machine and are not part of this set; the landing proof replaces them.

### Gemini's Q2 (stated as a limit by the advisor, 2026-12-24 11:20 AM)

What the lines do (`agents/safety/kill_switch.py:134-156`, read on the package tree): with the setting on, `probe_halt` looks at the lasting flag first and the old `/tmp/agent_halt` second, one after the other (`:146`), and answers "clear" if neither look found a flag (`:156`). What can happen: suppose only the old flag stands. A reader looks at the lasting path and finds nothing; before it looks at the old path, a writer migrates the stop (creates the lasting flag, `:514-520`) and someone runs an old-flag-only clear (`clear_halt()` with no path, `:595-604`). The reader then finds nothing at the old path either and reports "clear", although a stop stood on disk the whole time. That one check lets one step start; the next check sees the lasting flag. It needs three actors inside one reader's two file lookups during the cutover, while the runbook holds every service stopped (`docs/WATCHER_HALT_RUNBOOK.md:7`, `:11`). Gemini's fix in words (look at the lasting path once more before answering "clear") is not taken: the package's lines are not changed.

### Gemini's other findings, each read at its cited line (package tree on `d563a51`)

| # | Gemini says | Does the line say it? |
|---|---|---|
| 1 | No test has run on `36c0a3b` (or `16b1e35`) with B119, B97 and item 20 together; `tests/test_why_report_flags.py:1344-1359` now undoes B119 before `_b97_undo` | **Yes.** `:1345-1358` find and cut B119's block, `:1359-1360` then call `_b143_b144_undo`, which calls `_b97_undo` (`:1332`); the request's proof table and `suites.out` show no run on these bases. True on `d563a51` too |
| 2 | Q2, above | **Yes**, lines `:50`, `:514-520`, `:595-608` as cited; the two looks are at `:146` and the answer at `:156` (Gemini wrote `:145`, `:155`) |
| 3 | Fault 10: dropping `os.access(parent, R_OK|X_OK)` (`kill_switch.py:91`) is not caught, since `test_lookup_failure_blocks` (`tests/test_watcher_halt_persistence.py:75-95`) mocks `os.lstat`; Fault 2: the put-back sync (`:184-185`) is not caught by `:426-440` or `:675-696` | **Yes.** `:91` is that check; the test's four kinds are missing folder, directory, broken link and a mocked `lstat` (`:79-93`); no `chmod` or `0o111` case is in the file. `:433` fails only while the flag is gone, so the restore's own sync at `:185` runs for real; `:688` fails every `fsync`. One nuance: in a search-only (`0111`) folder a lookup is still accurate, so without `:91` an absent flag reads "No halt file present", which is true of the file but against the runbook's rule to refuse an unlistable folder; a standing flag is still found |
| 4 | Weak assertions: `test_unset_watcher_start_shows_reason` stubs `_safety_ok`; `test_hand_run_clear_line_leaves_durable_halt` exempts the smoke script from the "still stands" text and every clear line ends `2>/dev/null || true`; the 150-round test repeats one fixed callback; `test_unset_cli_preserves_main_flow` misses Fault 7; `test_argv_builders_unchanged` checks B97 only against its own copied hunks; the B109 mutants touch only the `else:` branch | **Yes**, each: `:760` `agent._safety_ok = lambda: False`, `:763`; `:504-505` the exemption (Gemini wrote `:503`), and `sweep_test.sh:64`, `sweep_run1.sh:53`, `sweep_preprod.sh:44`, `s145r1_smoke_tests.sh:29` all end `2>/dev/null || true`; `:658-670` one callback, no timing; `:608-638` has no assertion on "Legacy-only clear"; `tests/test_why_report_flags.py:1320-1328` skips when `_write_shared_halt` is absent (Gemini wrote `:1323`) and otherwise reverses `B97_HUNKS`; `tests/test_watcher_b109_loopback.py:2262`, `:2274` match `agents/watcher_agent.py:2273` and `:4132`, both in the `else:` branches |
| 5 | When both flags stand, `probe_halt` reports only the lasting one; migrating a 0-byte old flag replaces the caller's reason with "" | **Yes.** `:156` returns the first blocked result, the lasting flag; `:517-519` copy `old.reason`, which is "" for an empty file, so the new flag reads "Manual halt requested" |
| 6 | With nothing set, Gate 12's check imports WATCHER's module before `STAMP=`; Chapter 13's import installs two warning filters; as on main, a Chapter 13 request runs its LLM steps before dispatch refuses it, and `--once` runs no stop check | **Yes.** `gate12_launch.sh:84-85` import `agents.safety.kill_switch`, and `agents/__init__.py:32` imports `agents.watcher_agent`, whose `:3-4` are the filters; `agents/watcher_dispatch.py:521-568` (LLM pre-validation, `advisor.analyze()` at `:564`) come before `dispatch_*` at `:600-618`; `chapter_13_orchestrator.py:1501-1502` call `run_cycle()`, and `_check_safety()` is called only at `:704` in `run_daemon` |

**6 of 6 true at their lines** (Q2 counted). In five places the line number is off by one to three lines (`:145`, `:155`, `:503`, `:502`, `:1323`; also the sentinel Gemini places at `:903` is at `:888`), always next to the cited text. None says the landed code does something other than what the READY and the attack state; findings 3 and 4 are test gaps, finding 1 is answered by the landing proof (Q6). They are not taken in this landing and are recorded in row B97's note.

## Parts that wait (row B97)

- **The owner's cutover**, runbook "Prepare the cutover": choose the lasting path and folder, verify sync on that filesystem, and set the same `TFM_WATCHER_HALT_PATH` for every service and the operator shell, with services held. Until then a reboot still clears every stop.
- Row B173 (the relay reads the old path literally; runbook `:7`). The recorded Stage 4 launcher diff is refitted in this commit (lw45); the Stage 4 session runbook's derived-script hash literals are not (limit 4 of the two tests).
- Item 58's service unit.
- `docs/CHAPTER_12_WATCHER_AGENT.md:791`, `:1391`: the one-line `--clear-halt --run-pipeline` form, refused once the setting is on (NIT 1).

## On the live machine when this lands

Read from the code; nothing was done by this job.

1. **Leave `TFM_WATCHER_HALT_PATH` and `TFM_WATCHER_HALT_LEGACY` unset everywhere** (service environments, `nohup` launch shells, the operator's shell profile). The setting counts as on as soon as the name exists in the environment, even empty (`kill_switch.py:32-33`), and an empty or relative value then blocks every program with a path error (`:41-42`). Check with `env | grep TFM_WATCHER_HALT` in each environment before restarting anything; it should print nothing.
2. **An existing `/tmp/agent_halt`** keeps blocking exactly as on main. It is not migrated, moved or cleared by the landing. Do not create, copy or remove it to test the landing (`AGENTS.md:195`).
3. **A running WATCHER, loop or Chapter 13 daemon** keeps its old code until it is restarted. With the setting unset the old and new code read and write the same `/tmp/agent_halt`, so a mix of old and new processes agrees on the stop. Nothing needs to be stopped for the landing itself.
4. **Gate 12 (`gate12_launch.sh`)** now refuses to start while `/tmp/agent_halt` stands and no longer clears it. Before a Gate 12 launch, the lead clears any standing stop by hand and logs the clear (owner 2026-12-06 rule in row B97), for example `python3 -m agents.watcher_agent --clear-halt` with nothing set, which clears `/tmp/agent_halt` as main did.
5. **Chapter 13 daemon after its next restart** loads WATCHER's module at the first stop check. If that import fails in the daemon's environment, the daemon logs "Daemon error" and stops grading draws. A read-only check before restarting it: `python3 -c 'import agents.watcher_agent'` from the repository in the daemon's environment.
6. **Services:** no unit file is in the repository (item 58), so no service changes at landing. The cutover itself is the owner's and follows the runbook, with services held.
7. **Scripts that read WATCHER's output:** `--halt` now prints one more sentence, and a failed `--halt` or `--clear-halt` exits 1 with one line instead of a Python error.

## Landing order and what to check first

Landed since s777a's base: U4 (`4128f4f`) and item 49 (`ebb6f68`); item 19 was already in `d563a51`. None of them changes a file of this set except the to-do. Land first, in this order: item 25 (`package_i25_on_item20.diff`), then item 7 (`package_i7_on_item25.diff`); item 45 lands behind them. Landings that may also come first and are not given: round A, item 24. Before this one lands, on the main of that moment (`M`):

1. **Did a line move?** `git diff --stat ebb6f68 M -- agents/safety/kill_switch.py agents/walk_forward_gate_io.py agents/watcher_agent.py agents/watcher_dispatch.py agents/watcher_loop.py chapter_13_orchestrator.py gate12_launch.sh tests/test_gate12_cleantree_admission.py tests/test_watcher_b109_loopback.py tests/test_why_report_flags.py docs/WATCHER_HALT_RUNBOOK.md tests/test_watcher_halt_persistence.py agents/__init__.py docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff tests/test_stage4_miner_launch.py tests/test_why_report_auto.py`. Only `agents/watcher_dispatch.py` and `chapter_13_orchestrator.py` listed, and items 25 and 7 landed byte for byte as given: nothing else moved, and the hashes in both tables above hold. Anything else: in a fresh `git archive M` tree run `git apply --check -v --whitespace=error-all package_i45_land.diff`, then apply it and run `git apply --check -v package_lw45.diff`. With items 25 and 7 as given, the only offsets are watcher_agent hunks 6-16 (+30), chapter_13 hunk 1 (+8) and why_report_flags hunk 1 (+32), and lw45 has none. Any other offset means a line moved; any failure means a refit in context lines, each old and new line named. After `git apply`, a file whose hash differs from the tables holds another landing's lines: name them, as the Gemini request did for B119 and item 20.
2. **Per landing:**

| Landing | Its files that this package also changes | How to see whether a line moved |
|---|---|---|
| U4, item 49, item 19 | landed (`4128f4f`, `ebb6f68`; item 19 in `d563a51`); none of this set's files but the to-do | to-do refit (step 3) only; measured: none of the 15 code and test paths changed since `d563a51` |
| item 25 (given: `package_i25_on_item20.diff`) | `agents/watcher_dispatch.py`, `chapter_13_orchestrator.py`; also `tests/test_watcher_safety_repairs.py` (on this proof list) and the new `tests/test_watcher_trigger_approval.py` (added to it) | Measured: it applies on `ebb6f68` (Chapter 13 hunks 2-4 +9, hunk 5 +19) and no hunk overlaps item 45's. Its dispatch hunks start at `:278`, after item 45's at `:98`, so item 45's dispatch hunks move by 0; its Chapter 13 hunk at `:49` adds 3 lines before item 45's hunk. The proof runs `tests/test_watcher_safety_repairs.py` as item 25 left it |
| item 7 (given: `package_i7_on_item25.diff`) | `chapter_13_orchestrator.py`; also the new `tests/test_u5_grading_output.py`, which imports Chapter 13 (added to this proof list) | Measured: it applies after item 25 (Chapter 13 hunks 2-3 +34); its hunk at `:48` adds 3 more lines before item 45's hunk, so item 45's Chapter 13 hunk lands at +8 in all |
| round A (B109, item 34) | not given. Row B109's code is in `agents/watcher_agent.py`, and its test is `tests/test_watcher_b109_loopback.py`, both changed here; it may also add a pin to `tests/test_why_report_flags.py` | step 1. If it touches `agents/watcher_agent.py`, `tests/test_why_report_flags.py::test_argv_builders_unchanged` must find each of item 45's 16 `B97_HUNKS` exactly once (`:1325`): run that test after both land. If it changes `gate12_launch.sh`, the sum `e86463d2…` that this set lists and that `tests/test_stage4_miner_launch.py:43` pins no longer holds, so that test reds until its pin and the recorded Stage 4 diff are refitted on round A's launcher (`READY_lw45.md` point 6) |
| item 24 | not given and not on main; unknown to this job | step 1 |

3. **The to-do.** `todo_edit.diff` applies on `ebb6f68` only (to-do after it `76b23773…`): it makes item 49's "at this commit" line "at `ebb6f68`", fills `ebb6f68` into row B204 ("DONE this commit"), adds this set's top line and changes row B97. Items 25 and 7 land first and each rewrites the "at this commit" line at the top, so `git apply --check todo_edit.diff` will then fail. Redo by hand from `ROWS_i45.md`: the earlier landing's "at this commit" becomes "at `<its sha>`", fill its landing hash where a row says "this commit", and add this set's top line and the row B97 line as given there. `git diff ebb6f68 M -- docs/TODO_CONSOLIDATED.md | grep '^[-+]| B97 '` empty means row B97 itself is untouched.
4. **The Gemini ledger.** `exchange/gemini_ledger_i45_on_d563a51.diff` applies on `d563a51` and still on `ebb6f68` (`docs/exchange/GEMINI_LEDGER.md` is unchanged between them; `git apply --check` exit 0; the relay's own `exchange/gemini_ledger_i45.diff` does not: it was made when X-B179 was the last row). If item 18's or item 59's ledger line lands first, this diff fails on context. Then add the X-M1-ITEM45 line byte for byte from `exchange/gemini_ledger_i45.diff` at the end of `docs/exchange/GEMINI_LEDGER.md`, keeping the rows in review-time order as the earlier landings did (item 45's review is 2026-12-24 11:09 PST): after every row with an earlier time, before any with a later one. Then `grep -c '^| X-M1-ITEM45 ' docs/exchange/GEMINI_LEDGER.md` is 1.

## READY

Item 45 is ready to land on `ebb6f68` behind items 25 and 7 after the targeted proof in `PROOF_LIST_i45.md` (not run here), in two commits: the exchange commit (request, review, ledger line, the three records the request cites), documents only and as s777a gave it, then the landing commit, which holds item 45's package, lw45's three paths and the to-do, and holds `agents/watcher_agent.py` and `gate12_launch.sh` and is therefore the owner's by hand (`landing_paths.txt`: 33 paths, 2 by hand). Nothing changes at a reboot until the owner's cutover.

The reading of the two tests by a Claude agent that wrote neither (l093a, 2026-12-24): BREAK 0, GAP 7, NIT 4, "Land it with item 45: yes." On `e221909` with items 25 and 45: Stage 4 25 of 25 (12 of 24 without the package), the why-report file whole 24 of 24 gates and 21 of 21 of its own faults; no trace of the real stop flag, no message sent. Stated from it: P11 is falsely red in a tree under `/tmp`; P4 and P5 no longer read the real manifest and do not test path resolution, against what `READY_lw45.md` says; the launcher's written-down sum stays red after every later launcher landing until it is renewed (round A renews it); the old sums in `docs/drafts/pwc_backup_stage4_v1/SESSION_RUNBOOK.md:326` and `:363` are for the next documents set; two older gaps of the tests (a Stage 4 block that removes a stop, a commented-out step folder) stay.

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`. Proof and scratch folders: none (s799a's `/tmp/s799a.*` trees removed).

Nothing here measures hit rate, and nothing is judged by whether a seed is found.
