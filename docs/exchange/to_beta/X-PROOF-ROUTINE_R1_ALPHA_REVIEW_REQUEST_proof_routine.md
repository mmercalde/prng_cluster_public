# X-PROOF-ROUTINE R1 - Alpha review request: the proof routine of 2026-12-15 18:00 (design review, non-binding)

Written by the lead (Team Alpha), 2026-12-15 ~19:55 PST. Owner 2026-12-15 18:00, item e: one Beta review of the new routine, with d2's per-suite times and tonight's d3 targeted-proof result attached. **Non-binding.** It held nothing: d3 landed at `e170f9b` under the routine. The routine is already binding (landed `3b9c676`).

## Prior record

**Thread:** new. No earlier exchange thread on the proof routine (Searches run, S1, S4).

| Document | What it settles |
|---|---|
| `CLAUDE.md` proof-routine block (landed `3b9c676`, rules (1)-(4) at about :338-368) | The routine itself, verbatim below |
| `docs/PROOF_CORE_LIST.md` header (`3b9c676`) | The core list that every targeted proof adds |
| `docs/TODO_CONSOLIDATED.md` section 0, paragraph "Standing rulings of 2026-12-15 18:00" (`3b9c676`) | Same four rules; RETIRED: the 2026-12-11 22:05 fresh-copy full/short rule and the 2026-12-14 10:11 every-3rd-landing main proof |
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored), blocks 2026-12-15 18:00, 18:07, 18:08, 18:21 | The rules, the BASE cache, the docs-only validity sentence |
| same file, 2026-12-11 22:05 and 2026-12-14 10:11 | The rules this one replaces (owner's reason: 7-8 h proofs and 3-day debug cycles) |
| Your reviews that set "full fresh-copy proof before landing": `from_beta/X-WF-GATE-RETRAIN_R1_BETA_REVIEW.md` Q10, and the others listed under S2 | Earlier Beta advice this routine changes; **CHANGES A RULING of yours only as advice** (the owner decided) |

**Labels:** the routine itself: ALREADY RECORDED (owner, binding). The open design points (BASE cache format, nightly run, splitting long suites): in design by Codex (SER8), not landed; one Claude attack round follows.
**Not searched:** rig hosts, SER8, the Kamrui, the private repository.

## Request

- **Review class:** DESIGN (a process rule, already binding; no code under review).
- **Base commit:** `e170f9b` (main at the relay).
- **Files under review:** `CLAUDE.md` proof-routine block (about :338-368); `docs/PROOF_CORE_LIST.md` header; `docs/TODO_CONSOLIDATED.md` section 0 paragraph "Standing rulings of 2026-12-15 18:00"; attachments `docs/drafts/proof_routine_20261215/ATTACH_A_d2_times_est_out.txt` and `docs/drafts/proof_routine_20261215/ATTACH_B_d3_targeted_COMPARE.txt` (sha256 in `docs/drafts/proof_routine_20261215/SHA256SUMS`).
- **Positions:** one per question, from `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`, as `AGENTS.md` section 5 sets out.

## The routine (owner 2026-12-15 18:00, verbatim; (2) with the 18:21 addition)

1. Landing gate = targeted proof: every test file that imports or names a changed path, plus docs/PROOF_CORE_LIST.md, run in NEW only, using every core. land_defaults runs only when Step 5 or the landing path changes.
2. BASE is run once per main commit and cached (results + per-suite times, keyed by main sha). NEW reds are compared against that cache; a red not in the cache is rerun alone in both. A cache stays valid across docs-only commits (no change outside docs/ and *.md files).
3. Full proof = a nightly unattended run on main (nohup, CPU only), not tied to landings. A new red there is traced to its landing and fixed forward.
4. Each item gets at most two attack/fix rounds. After that, the remaining findings come to me as one list: fix, or state as a limit.

Owner 18:58, for the design: each test file runs in its one correct form (pytest or script), never both, and rc-5 "no tests" entries are dropped; the longest suites are split or run first so one suite does not set the floor.

## Attached evidence

1. **d2 per-suite times** (full proof of d2, 2026-12-14; max of BASE and NEW, seconds): attachment A (`docs/drafts/proof_routine_20261215/ATTACH_A_d2_times_est_out.txt`). Top: `test_step1_search_record_stage1` (script) 4751, `test_s172_admission_stall` 2261, `test_item4c_history_binding` 1440, walk-forward selftest W 1409, `test_r22_lightgbm_final_fit_settings` 1330. d2 total 24,572 suite-seconds.
2. **Tonight's d3 targeted proof** (first run under the routine; package_s382a, row B123): NEW `3c7a506` = `cbcfb00` + package, BASE `cbcfb00`. List: 61 test files that name a changed path + 14 core = 70 files, 110 entries (both forms were run tonight, before the 18:58 one-form rule). 18:07-19:00 PST, 53 min wall, 4 clones per side, longest first. Result (attachment B, `docs/drafts/proof_routine_20261215/ATTACH_B_d3_targeted_COMPARE.txt`): NEW-only red 0; BASE-only red 0; red in both with different failing names 0; red in both with the same failures 18 (all known rows); pass in both 44; rc 5 in both 45; 3 new test files pass in NEW. For 9 of the 18 script suites no failing names could be parsed; their FAIL lines were compared directly and match apart from timestamps, temp paths, run ids, set order and free-byte counts. `test_step1_search_record_stage1` took 46 s tonight against 4751 s in d2 (load, not the suite). BASE results kept as the first BASE cache: `~/tfm_proof_cache/cbcfb00/base_results.json` (per suite: kind, rc, counts, failing names, seconds, log sha256).

## Questions

**Q1.** **(list rule).** "Imports or names a changed path": which kinds of dependency does it miss in this repository (a suite that runs a changed script through a subprocess under another name, a changed JSON manifest or config read at run time, a changed shell script)? Is the core list enough to cover those, or should the rule add a reverse lookup? Alpha's position: subprocess-run scripts and run-time JSON/shell inputs can be missed; the core list covers some, not all.

**Q2.** **(docs-only validity).** Some suites read `*.md` files (for example `todo_landing_check` reads `docs/TODO_CONSOLIDATED.md`). Is a cache kept across a docs-only commit safe for those suites, or should such suites be marked "always rerun"? Alpha's position: suites that read `*.md` files should be rerun, not taken from the cache.

**Q3.** **(matching a red).** For script suites with no parsable test names, what should count as "the same red" when comparing NEW to the cache? (The owner's 16:46 rule for d7b: gate name plus a stable message part, with temp paths, mount paths and print truncation removed.) Alpha's position: use the d7b rule (gate name plus a stable message part after masking).

**Q4.** **(nightly lag).** A red the targeted list missed is found by the next nightly run, up to a day later, and fixed forward. Is there a class of change where this lag is not acceptable (dataset authority, WATCHER, the coordinator), and what would you add for it?

**Q5.** **(load).** Times moved by a factor of 100 with load (attached evidence 2). Which suites in attachment A look load- or timing-sensitive enough to flip red under full-core load, and how should the routine tell a load flake from a real red (rule 2's "rerun alone in both")?

**Q6.** **(anything else)** you would change in rules 1-4.


## Searches run

- S1 `grep -rliE 'targeted proof|proof routine|BASE cache' docs/exchange` - no hits.
- S2 `grep -rliE 'PROOF_CORE_LIST|fresh-copy proof|full proof' docs/exchange` - 16 from_beta reviews and 4 to_beta requests (proof advice inside other threads; none is about the routine).
- S3 `grep -niE proof docs/exchange/LEDGER.md` - only rows of other threads.
- S4 `grep -n X-PROOF docs/exchange/LEDGER.md` - no hits; the thread name is free.
- S5 `grep -nE 'targeted proof|nightly' CLAUDE.md` - the routine block (:341, :347).
