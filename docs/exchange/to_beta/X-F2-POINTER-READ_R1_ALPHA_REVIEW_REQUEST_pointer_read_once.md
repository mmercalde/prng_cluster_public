# X-F2-POINTER-READ R1 - Alpha review request: CODE review before commit (scraper unit F2, the dataset pointer read once; miner/dataset_authority.py)

## Prior record

**Thread check.** No thread on this subject: `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i 'F2\|POINTER'` on main `b7122c4` lists nothing. This request opens X-F2-POINTER-READ.

**Documents that decide or record the subject**

| Document | What it settles |
|---|---|
| `docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md:106` (your Finding 2) and `docs/exchange/to_beta/X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md` | The pointer is read more than once per resolve, so a pointer replaced between reads can give a record whose parts come from two versions. The fix lands before any real draw is staged; F2 is its own unit |
| `docs/DATASET_PUBLICATION_SCHEMA_v1.md:26`, `:66` | The pointer manifest is replaced whole, by atomic `os.replace` |
| `docs/TODO_CONSOLIDATED.md` rows B175, B181, B182 (landed `b7122c4`) | The follow-ups the owner moved out of this unit: the parent's frozen manifest digest handed to the Step 1 child (B175); size and record count from other bytes than the sha256 (B181); case 1 raising malformed-field errors raw (B182) |
| Owner rulings 2026-12-19 3:20 PM (round 1), 4:34 and 4:38 PM, 6:46 PM (round 2's seven points), 7:06 PM (the torn-pointer limit), 8:25 PM (two more limits) | Quoted in `READY_s442a.md`, `LEAD_NOTE_s436a.md` and `LEAD_NOTE_s442a.md`, folder below |

**Labels**

| Item | Label |
|---|---|
| Your Finding 2 and the unit F2 | ALREADY RECORDED |
| The code (round 1 s436a, round 2 s442a) and the four status words | NEW |
| Stated limits L1 to L10 below | NEW as measured or read results; the owner has accepted each as a limit |
| Gate 22 red while the new test files are untracked | ALREADY RECORDED (status; owner 4:34 PM: commit the files, never widen Gate 22) |

No CHANGES A RULING item. **Not searched:** the rig hosts, SER8 archives, the private repository, project files outside the repository.

## Request

- **Review class:** BEFORE COMMIT. `miner/dataset_authority.py` is parity-governed and hand-landed; it is read by WATCHER's dataset gate, Step 1 and the RANGE-MINER fleet preflight.
- **Base commit:** `b7122c4c6b483538a5795c2a9d09716c2e7342c9` (current main). The package was built on `f7546c4`; between the two only `docs/TODO_CONSOLIDATED.md` changed, and the package applies to `b7122c4` unchanged.
- **Where the work is:** `/home/michael/tfm_worktrees/f2-beta-20261219`, a clone of `b7122c4` with no remote and the package applied, uncommitted. Read it there. `git diff` shows the one changed file; the five test files are untracked. The records are in `docs/drafts/f2_pointer_read_20261219/` of that tree (`SHA256SUMS_lead` lists them). That tree holds no real dataset, pointer or draw file; do not open the main tree's `daily3*.json` files.
- **Files under review (sha256):**
  - `miner/dataset_authority.py` (1,610 lines; +293 -33 against main) `972fc04a6af734d8627c9940568e88703c68798864f507d2022ae73644a10ec8`
  - `tests/test_f2_pointer_read_once.py` (new) `9a43966e7bda8617a0af75bd787db27a9efbff35fa3a7fda8e0971e566406c11`
  - `tests/test_f2_r1_beside_pointer.py` (new) `5139b6f0b9f3e58ba0e94cb7ec72e8e35fbacacca2f2bedf802b53ed2469d4e8`
  - `tests/test_f2_r2_check_error.py` (new) `1b9584e42504bad044be296e577d0753fb8692ca1bc22491a922137e306f9336`
  - `tests/attack_s433a/test_s433a_f2_attack.py` (new) `057b441796f4dabc012f915cf5161ff0d63910b45d7a0f4a04ec1bd829696fdf`
  - `tests/attack_s440a/test_s440a_f2_attack2.py` (new) `f6bca91f36b1cc491a1f70d2ec26041cc2bd527e6625597633e9ece440c5a16d`
- **Records** (`docs/drafts/f2_pointer_read_20261219/`): `READY_s436a.md` and `LEAD_NOTE_s436a.md` (round 1), `ATTACK_s433a.md` and `ATTACK_s440a.md` (the two attacks), `READY_s442a.md` (round 2, the last: the rule table, the four status words, limits L1 to L8, mutants, suites, hunk list) and `LEAD_NOTE_s442a.md` (limits L9, L10), `package_s442a.diff` (cumulative against `f7546c4`), `r2_only_s442a.diff`, the lead's rerun runner `f2r2_rerun.sh` with its output `f2r2_rerun.out`, `NEW_f2.log`, `BASE_p05_gates.txt` and `NEW_p05_gates.txt`.
- **Who wrote what:** builds by Claude agents (an earlier build, s426a; round 1 s436a, trimmed by the lead; round 2 s442a). Attacks by s433a and s440a, neither of whom wrote the code. Round 2 is the last round; by the owner's ruling (4:38 PM, restated 8:25 PM) there is no attack on round 2, and this review comes next.

**What it is.** One read of the pointer per resolve: its bytes are read once, the record's digest is the digest of exactly those bytes, and nothing re-reads the pointer by path. For an explicit version file (case 2, `resolve_dataset_path`), a pointer beside it is this file's manifest only when the normal pointer check accepts it and it names this file; any other beside pointer is recorded with its digest and one status word (`unparseable`, `refused_as_manifest`, `not_this_version`, `check_error`), never as the manifest. A named file that is not a regular file is refused before a byte is read, in both cases. The record refuses a status without its digest and an unknown status word. With nothing damaged, the record is byte-identical to main's.

**Evidence, with its limits.** CPU only, synthetic fixtures (the agents'), plus the lead's rerun on VM101, 2026-12-19 8:27 PM (`f2r2_rerun.sh`, output `f2r2_rerun.out`): two clones of `b7122c4`, BASE clean and NEW with the package, each holding byte copies of the three real published files, read-only.

| Check | Result |
|---|---|
| Package sums, module sha on each side | OK (BASE `365c8e3e...`, NEW `972fc04a...`) |
| The five F2 test files on NEW | 175 passed, 2 xfailed (GAP-1 limit L1, GAP-3 row B181), as READY |
| `tests/test_s172_phase6_p05_dataset_authority.py`, all gates, no `--fleet`, BASE then NEW | 37/37 green on both; real-pointer gates 1, 2, 24, 26, 29, 30, 31 pass on both; no gate differs |
| The main tree's three real files after the run | unchanged (sha256 checked) |
| s442a's own suites (READY): every test file that names `dataset_authority`, 35 files, BASE against NEW | no red caused by the package; every red outside the F2 files is the same on both sides |
| s442a's mutants (READY) | 61; 54 killed; 7 survive: six equivalent (M13, X02, X03, X04, X05, X14), R19 a test-harness wait |
| Gate (e) under load (READY) | 0 red in 48 runs at load average up to 44.6 |

Not yet run: the landing proof (every test file that imports or names `miner/dataset_authority.py`, every file the package adds or changes, and `docs/PROOF_CORE_LIST.md`). It runs after this review.

**Stated limits (owner-accepted, 2026-12-19).** L1 to L8 are in `READY_s442a.md` "Limits", word for word; L9 and L10 in `LEAD_NOTE_s442a.md`. In short:
- L1 the torn pointer (owner 7:06 PM, his text): "the pointer is replaced only by atomic swap from the repo's own writers; a torn pointer needs a hand copy (cp/scp) or a writer outside the repo, which is outside the publication contract; the live VM101 pointer predates stage_release.py and how it was written is unknown."
- L2 the cost of case 2 is the size of the file the pointer names.
- L3 case 1 raises the malformed-field classes raw (row B182).
- L4 the pointer file itself being a FIFO blocks (round 1).
- L5 the split is by exception class (two consequences, READY).
- L6 the explicit version file itself being a FIFO blocks case 2 (pre-existing on main).
- L7 a non-regular file swapped in after the checked open is never read; the size is still read by path (row B181).
- L8 size and record count from other bytes (row B181).
- L9 "An unopenable beside pointer: case 2 raises, as on f7546c4; no digest-less check_error."
- L10 "Nesting past the recursion limit: check_error, type-based rule kept; the manifest digest stays empty."

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1 - Your Finding 2.** In both cases (`resolve_pointer`, `resolve_dataset_path`), is the pointer read exactly once per resolve, is the record's manifest digest the digest of exactly the bytes that were parsed, and is there any remaining path that re-reads the pointer by path inside one resolve? Is your Finding 2 closed, within limit L1?

**Q2 - Undamaged records unchanged.** With nothing damaged, is the serialised record (`to_provenance`, `run_provenance_record`, the written provenance file) byte-identical to main's, so that no existing hash or search identity changes? Is there an undamaged input for which it is not?

**Q3 - The beside pointer.** Is a beside pointer recorded as this file's manifest only when the normal pointer check accepts it and its filename and version_id equal the explicit file, and in every other case recorded with its digest and one status word, never as the manifest digest? Is "refused wins over names another version" applied everywhere?

**Q4 - The rule table.** `READY_s442a.md` "The rule table" assigns each step and exception class to `unparseable`, `refused_as_manifest`, `check_error` or a raise. Is any row wrong for the owner's rule (a fault in the bytes or fields of a file gives `unparseable` or `refused_as_manifest`; the check itself could not run gives `check_error`; KeyboardInterrupt and SystemExit propagate)? Is there an exception class the table does not cover?

**Q5 - Non-regular named files.** `_open_named_version`: one non-blocking open, `fstat` on that fd, anything not a regular file refused before a byte is read, the hash and record count taken from that one open. Can any non-regular file (FIFO, socket, device, directory) still be read or block, in either case, outside limits L4 and L6?

**Q6 - The record's own check.** `FrozenDataset.__post_init__`: both beside fields or neither, and only a known status word. Does any caller build a record that this now refuses (the `FrozenDataset(**record)` round trips in `tests/test_s172_resolved_execution_set.py` and anywhere else)?

**Q7 - The limits.** Are L1 to L10 fairly described, and does any of them hide a case that would give a wrong record in a realistic run on this system today?

**Q8 - The tests.** Does any test pass on a fact it does not check? Name any behaviour in Q1 to Q6 that no test or mutant would catch if it broke, beyond the six equivalent mutants.

**Q9 - Anything else** that should hold this commit.
