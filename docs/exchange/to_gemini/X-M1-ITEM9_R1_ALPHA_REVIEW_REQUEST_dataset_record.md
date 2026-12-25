# X-M1-ITEM9 R1 - Alpha review request to Gemini: item 9, one read of the dataset file for its size, sum and record count (M1 item 9; row B181)

Drafted by one Team Alpha agent (Claude, task s781a), 2026-12-24, on the base named under "Base commit". It wrote none of the code under review. Codex built the package (cx-lb09, 2026-12-23); a Claude agent attacked it (l013a: BREAK 0, GAP 1, NIT 2). Gemini reviews it in Beta's place, under the yes quoted under "Request". **The package changes four paths: `miner/dataset_authority.py`, two existing test files, and one new test file. It changes no other line.**

## Prior record

**Searches run**, 2026-12-24, on the base. Scope "the record set" below means `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.

- S1 `/bin/grep -rlE --exclude=LEDGER.md 'B181|size and record count from other bytes|GAP-3: size' <the record set>`: 6 files: `docs/TODO_CONSOLIDATED.md`; the F2 R1 and R2 requests and the R3 reply (`docs/exchange/to_beta/X-F2-POINTER-READ_*`); Beta's F2 R1 and R3 reviews. Not read beyond the lines cited here.
- S2 `/bin/grep -rlE 'ITEM9[^0-9]|ITEM9$|item9|M1 item 9[^0-9]|lb09|l013a|cx-lb09|test_b181' <the record set> docs/drafts`: nothing. **No request, review or record of item 9 is on main.**
- S3 `ls docs/exchange/to_gemini docs/exchange/from_gemini` and `/bin/grep -nE 'ITEM9[^0-9]|item 9[^0-9]' docs/exchange/GEMINI_LEDGER.md docs/TODO_CONSOLIDATED.md`: five Gemini threads on main (B123-D3, B179, B39, M1-ITEM19, M1-ITEM25); none for item 9; no ledger line; the two to-do hits are other rows (B111, B166).
- S4 `/bin/grep -n 'B181' docs/TODO_CONSOLIDATED.md`: row B181 at `:484` (read in full; status `OPEN, not built; after F2`) and row B184 at `:487` (F2, read its first cell).
- S5 the strategy and the route: `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:65` ("remaining actual same-read gap (9)") and `:121` ("finish applicable corrections 9/20/23/50"); `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` (the route); `AGENTS.md:160-166` and `:264`; `CLAUDE.md:400-401`. Read as lines.
- S6 the commits since the package's base: `for c in $(git rev-list b6f5e60..<base>); do git diff-tree --no-commit-id --name-only -r $c -- miner/dataset_authority.py tests/attack_s440a/test_s440a_f2_attack2.py tests/test_f2_r3_lookup.py tests/test_b181_dataset_single_read.py execution_set.py miner/range_miner_worker.py; done`: none of the 25 commits touches any of them (the last two are the only modules `miner/dataset_authority.py` imports from the repository, `:184`, `:1522`, `:1530` in this copy).
- S7 callers changed since the package's base: `git diff --stat b6f5e60 <base> --` over every program that calls `resolve_pointer`, `resolve_dataset_path` or `_frozen_from_pointer_manifest` outside `tests/`: `scripts/stage_release.py` (M1 item 6, `36c0a3b`, now calls `_frozen_from_pointer_manifest` at `:255` and `:289`), `chapter_13_diagnostics.py` and `agents/watcher_agent.py` (neither changes a dataset-authority call).
- The builder's and the attacker's prior records are in the records folder (`READY_lb09.md` and `ATTACK_l013a_item9.md`, first sections).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:484` (row B181) | The fault: for an explicit dataset file the size, the sha256 and the record count are three reads, so a file replaced between them gives a record whose size and count describe other bytes than its sha256. OPEN, not built; after F2 (owner 2026-12-19 6:46 PM) |
| `docs/TODO_CONSOLIDATED.md:487` (row B184) | F2, the pointer read once, landed; its limits L1-L13 |
| `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md:64-66` | F2 limits L6 (a directly named FIFO blocks), L7 and L8 (size by path; size and count from other bytes: row B181) |
| `docs/exchange/from_beta/X-F2-POINTER-READ_R1_BETA_REVIEW.md:87` | Beta Q7: L1-L8 fairly describe that scope |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:65` | Track 3: "remaining actual same-read gap (9)" |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route (quoted under "Request") |
| `AGENTS.md:160-166`, `:264`; `CLAUDE.md:400-401` | The before-commit review classes, which name `miner/` (quoted under "Review class") |
| `scripts/owner_land.py:87`; `scripts/gate12_parity_gate.py:179` | `miner/` is landed by hand; `miner/dataset_authority.py` is a governed file |

**Labels**

| Item | Label |
|---|---|
| Size, sum and count from different reads | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:484`) |
| Stale path size on the pointer route | ALREADY RECORDED (F2 L7, L8, R1 request `:65-66`) |
| A directly named FIFO blocks at the open (question 9-3) | ALREADY RECORDED (F2 L6, `:64`); an accepted limit. Refusing it would be CHANGES A RULING; not built, not asked |
| The attack's GAP-1, NIT-1, NIT-2 | ALREADY RECORDED (`ATTACK_l013a_item9.md`, section 6); NEW to the master list |
| A new caller of the changed function since the package's base (`scripts/stage_release.py`) | NEW (S7) |
| Three test files that name the module and are not in the READY's list | NEW (see "Proof") |
| The package | NEW |
| Which reviewer the documents name for a change in `miner/` | not decided here; see "Review class" |

**Not searched:** VM101 beyond this worktree, the Kamrui, SER8, the rigs, the private repository, project files outside the repository, `logs/` (the owner's ruling file; the yes below is quoted from item 41's request, `X-M1-ITEM41_R1`, not read by the drafting agent), the brief's design and check files (`CHECK_s663a.md` and others), the builder's scratch folders (`/tmp/lb09-*`), the attacker's probe `compare_records_item9.py` and its logs (not in this copy), the U4 scraper package beyond its request's file list, and the M1 table the strategy refers to.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) He said yes to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (b) That trial named two items, items 25 and 52 (2026-12-23 10:31 AM). **Item 9 is not one of them. The advisor, not the owner, named item 9 for this route** (the lead's brief for this request, s781a). No yes of the owner that names item 9 is quoted here.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- **Review class:** BEFORE COMMIT. The package changes `miner/dataset_authority.py`, which is landed by the owner's hand (`scripts/owner_land.py:87`, `HAND_LANDED_DIRS = ("miner/", "agent_manifests/")`) and is a governed file (`scripts/gate12_parity_gate.py:179`), and the documents name `miner/` as reviewed before commit (`AGENTS.md:163`). It is built by Codex, so by the workflow v1.4a (`:192`, above) it gets a Claude attack and a Gemini review, not Beta. **Decided by the advisor, 2026-12-24 12:18 PM: Gemini reviews it; the landing stays by the owner's hand.** The documents also say: `AGENTS.md:163`, the table addressed to Beta, word for word: "| Coordinator, worker and kernel code (`miner/`, `prng_registry.py`, `sieve_gpu_worker.py`) | Documents |" under "Before Michael commits"; `AGENTS.md:264`: "Gemini's reviews are not binding and do not replace yours."; `CLAUDE.md:400-401`, under "Beta reviews": "Before-commit review classes: coordinator, worker and kernel code, and the verifier and launch path for runs that count."; and the READY itself plans "Beta review before commit for the governed verifier path". Gemini's review is not binding and holds nothing. The lead verifies each finding at its cited line; the owner decides what is done with it.

### Base commit

- **Base: `4128f4ff68dca2a3605b6c1185b99bd9288fb284`** (main; last commit: "U4: the draw scraper run program daily3_scraper.py, built in part; it fetches and stages nothing real yet (Beta X-U4-SCRAPER R1, its one LIVE objection fixed; Claude attack s742a, its BREAK a stated limit; row B230; record docs/drafts/u4_land_20261224)"). Written by s781a on `d563a51`; brought to this base by the lead, who ran the searches S4 and S6 and `git apply --check` again. This review copy is a clone of main's head when the lead builds it, with `package_lb09.diff` applied and nothing committed. The build script refuses any base that is not main's head, and checks the sha256 of every file below before and after the package is applied. Elsewhere this request says "the base" for this commit.
- The package was built on `b6f5e60` (`READY_lb09.md`, "Base"); the attack (l013a) ran on the same commit. No commit from `b6f5e60` to the base touches the four paths or the two repository modules the miner file imports (S6). What the READY says about main still holds on the base: `miner/dataset_authority.py` has the READY's before-sha256, and the rows and lines it cites say the same, at new line numbers (row B181 `:451` is now `:484`; B182, B184, B185, B191 moved by the same 33 lines; `CLAUDE.md:345` and `:365` are now `:400` and `:420`).
- Measured by s781a on the base in a `git archive` tree after `git init`, with `git apply --check -v --whitespace=error-all`: the package applies, four files, no whitespace error; after `git apply` each file has the READY's sha256 (table below). The tree was removed.
- **No test has been run on the base**, by anyone. See "Proof".

### Files in the copy

| File | Lines after | sha256 on the base (before) | sha256 in this copy (after) |
|---|---|---|---|
| `miner/dataset_authority.py` | 1,724 | `3c2d853c2cb31e70aa87f9be837f6a8f54327b78542c19c7bdae63ad0c32e0fa` | `28f63220982db2d0d3ff2fec4c359be75ad73caba61800273de332d69ab3fc80` |
| `tests/attack_s440a/test_s440a_f2_attack2.py` | 380 | `f6bca91f36b1cc491a1f70d2ec26041cc2bd527e6625597633e9ece440c5a16d` | `933543ab713de07058ad9a5eba6b5ca6fb36d3593200c2894a9e0d9aeab80482` |
| `tests/test_f2_r3_lookup.py` | 502 | `709109e0611b034c6d89ff6214d705b9d560cdf50f006f21b636937b43c57c72` | `0c8c808c7b21b63b2587ea57836babba6524efd3606e6dc390798593b3613f0e` |
| `tests/test_b181_dataset_single_read.py` (new) | 219 | — | `8e757b09ec5037b8a3e8988b677d80b23a5d700c26de62a2262dc93e5465be9c` |

Records, in `docs/drafts/item9_gemini_r1_20261224/`:

| File | What it is | sha256 |
|---|---|---|
| `package_lb09.diff` | The package, the diff under review (22,697 bytes, four files). Read this first | `1f567e2fcbf593d18b04a25f575dfea0e79f65949978092d9dddbc88725a3c43` |
| `READY_lb09.md` | The builder's report (Codex, cx-lb09) | `6555805ef811e8ba8e28db23b3069e0fed1cdef4bb20e0686748fef623155b5e` |
| `ATTACK_l013a_item9.md` | The attack (Claude agent l013a) | `2d889ee555e7c4aee73d5a231a55a7d7333639ecb555159ee77325570c677880` |
| `test_l013a_item9.py` | The attacker's own 34 cases; a record, not part of the package | `21561efc677f071b7b2251dfdc5c5011f48c093699a0126e979aecf8da9b9855` |

Please reach your own answers from the code first; the attack report is one reader's opinion.

## What the package does

All lines are those of the files in this copy.

- **A file named directly** (an explicit version, `:903`, or any other file, `:945`) is opened once by `_read_direct_identity` (`miner/dataset_authority.py:260-267`). With the record count on, the whole file is read into memory once, and size, sha256 and count come from those bytes (`:266-267`, `:234-243`). With the count off, the bytes stream into the digester through `_SizedRead` (`:246-257`), which counts what it delivers, and the record keeps `-1`. The digest prefix in a version file's name is still checked before the count (`:904-910`).
- **A file named by a pointer** (`_frozen_from_pointer_manifest`, `:590-708`) is opened by the existing checked open (`_open_named_version`, `:711-740`: non-blocking, `fstat` on the open descriptor, anything but a regular file refused). The descriptor's size is checked against the manifest before reading (`:656-663`); the file is read once (`:664`); the length read is checked again (`:666-670`); sha256 and the optional count come from the same bytes (`:672-688`). Main checked the size by path before the open.
- **The beside-pointer check** for an explicit version still reads the named file a second time, through the pointer route (`:818`), and compares only its sha256 (`:836`) (READY, "Implementation and limits").
- **Tests.** The new file (`tests/test_b181_dataset_single_read.py`) replaces the file between reads, or rewrites it in place, and checks the record is that of one read. Two existing files are retargeted to the new I/O points: the GAP-3 case in `tests/attack_s440a/test_s440a_f2_attack2.py:272` changes from a strict expected failure to an ordinary test; `tests/test_f2_r3_lookup.py:135` renumbers the stat calls (two path-size stats are gone) and adds two injections at the explicit open and the descriptor's size probe (`:177-221`).

## The attack's findings

1. **GAP-1, open.** A pointer that names a file that cannot be opened, with a wrong size in its manifest, now reads `check_error` in place of `refused_as_manifest` (through the alias the error becomes a raw `PermissionError` in place of `DatasetIdentityError`). The READY does not say so; the attack asks for one line in its limits and no code change.
2. **NIT-1, open (no change asked).** When a pointer names a directory or a FIFO, the refusal's text changes ("is a directory" / "is a FIFO" in place of the size text); the class is the same.
3. **NIT-2, open (no change asked).** A directly named FIFO that does get a writer now records the size it read, not `0`; limit L6 itself is unchanged.
4. **Question 9-3, an accepted limit.** A directly named FIFO is not refused and still blocks at the open (`:261`, F2 L6). The owner accepted it; it is not built and not asked here.

## Stated limits

1. A writer that changes the file in place while it is being read can still give mixed bytes; the record is then that of the one read (READY, "Implementation and limits").
2. The beside-pointer check reads the named file again (`:818`), as on main (F2 L2).
3. F2 limits L1-L6 and L9-L13 carry forward (row B184).
4. GAP-1, NIT-1, NIT-2 and question 9-3, above.
5. The record of an ordinary, unchanged dataset is the same byte for byte (attack, section 3: 90 lines per tree, count on and off); only the cases in its table differ.

## Proof

Nobody has run a test on the base. All numbers are CPU only, one test file at a time, on made-up files, on `b6f5e60`.

| Run | Who | Result |
|---|---|---|
| any test file | builder | none ran: the memory-scope launcher failed (`Failed to connect to bus`); syntax only |
| `tests/test_b181_dataset_single_read.py` | l013a | 10 failed without the package, 10 passed with it |
| `test_l013a_item9.py` (attacker's) | l013a | 31 passed, 3 failed without; 34 passed with |
| `tests/attack_s440a/test_s440a_f2_attack2.py` | l013a | 26 passed, 2 xfailed without; 27 passed, 1 xfailed with |
| the other files that import the module (attack, section 5 table) | l013a | no file red only with the package; several files red in both trees (attack, section 5, "A file red in both trees proves nothing about this package") |

Left out by the attack: `tests/test_discovery_boundary.py` (stopped for memory in both trees, results equal up to then), `tests/test_step1_b123_published_trial_config.py` and `tests/test_hash_policy_b1_b6.py` (time limit; the latter run test by test), `tests/test_grading_link.py` and `tests/test_ll6_inference_bundle.py` (by order), `tests/test_s172_phase6_p05_dataset_authority.py` (opens the live dataset; the owner's landing proof), `tests/test_step0_trse_repair.py` (reads the live tree).

Not in the READY's list of 56 files, and not run by anyone: three test files that name the module on the base and came after the package's base: `tests/test_stage_release_u3.py` (`36c0a3b`; patches `_open_named_version` at `:84`), `tests/test_dataset_release.py` (`684a012`; imports `read_pointer_manifest` at `:37`) and `tests/test_b35_step2_pin_default.py` (names the step `dataset_authority_p0_5` at `:318` only).

## Scope

In scope: whether size, sha256 and count now come from the same bytes on every route the row names; whether a file main judged rightly is now judged otherwise; GAP-1 and who reads it; anything read twice or left open; whether the tests check what they say; what a landing proof must run. All of it can be answered by reading.

Out of scope: question 9-3 (an accepted limit); F2's design and limits L1-L6, L9-L13; rows B182, B185, B191 and item 43 (they touch the same file and land after, READY 9-6); the U4 scraper; the sieve, the pipeline steps and any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. This package decides which bytes a dataset record describes. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Can size and sum still come from two different files at any moment of a swap?** Read `miner/dataset_authority.py:260-267`, `:903`, `:911`, `:945-952` (named directly) and `:655-688` (by pointer), with `:711-740`. Consider a rename over the path and an in-place rewrite, before the open, between the open and the read, and during the read.

**Q2. Can a good file now be refused, or a bad one accepted, that main judged rightly?** Compare the pointer route's order (open `:655`, size `:656-663`, read `:664`, length `:666-670`) with main's (size by path, then open), and the count's decode (`:240-243`) with main's `count_records` (`:212`). The attack's section 3 table lists the differences it found.

**Q3. Who reads the changed answer of GAP-1, and what do they do with it?** The status word is set at `:818-829`. The alias route's new `PermissionError` reaches callers that catch `DatasetAuthorityError`: `scripts/provision_dataset_fleet.py:73-79` (catches only that class); `scripts/stage_release.py:246-257` (`read_pointer`, then `:824-826`, which catches `OSError`) and `:289` (then `:806-808`); `agents/watcher_loop.py:1252`, `:1526`; `chapter_13_diagnostics.py:252`. Fix, or a line in the limits?

**Q4. Is anything read twice or left open?** Read `:261` and `:655` (the opens), `:234-243` (the in-memory streams), `:664` (the whole file read on the pointer route, with the count on or off), and `:903` with `:818` (the named file read twice for an explicit version).

**Q5. Do the tests compare what they say?** `tests/test_b181_dataset_single_read.py:123-134`: the in-place rewrite expects `len(NEW)`, which equals the old length by construction (`:125`). `:202-219` expects the match `"manifest claims"`, which the three refusals at `miner/dataset_authority.py:660-661`, `:669-670` and `:686-687` all hold. `tests/test_f2_r3_lookup.py:135`, `:177-221`; `tests/attack_s440a/test_s440a_f2_attack2.py:272`.

**Q6. What must a landing proof run?** `CLAUDE.md:425` (every test file that imports or names a changed path, plus `docs/PROOF_CORE_LIST.md`); the READY's 56 files and the three above; `tests/attack_s440a/test_s440a_f2_attack2.py:60` (needs the old commit `f7546c4` from git); `tests/test_s172_phase6_p05_dataset_authority.py` (the owner's, opens the live dataset); and `scripts/gate12_parity_gate.py:179` (the landed bytes on all three rigs before the next governed GPU run).
