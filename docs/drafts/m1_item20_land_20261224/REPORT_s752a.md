## Prior record

**1. Searches run**, at `c7f34e3`, from the worktree root, `/bin/grep -rlE <term>` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (the `TB_RULING_*` glob also takes the requests):

| Term | Files |
|---|---|
| `_clear_new_draw_flag` | 0 |
| `new_draw\.flag` | 9 |
| `load_json_safe` | 0 |
| `previous_diagnostics` | 10 |
| `run_soak_c` | 6 |
| `ITEM20\|item 20` | 5 |
| `counted twice\|count(s)? (it\|one draw) twice` | 2 |

Also, for the landing set: `/bin/grep -n` in `docs/TODO_CONSOLIDATED.md` for `previous_diagnostics`, `this commit`, the B-row numbers and the table headers; and the forms of the item 10 and B35 landing sets on main (`docs/drafts/item10_landing_set_20261223/`, `docs/drafts/b35_land_r3_20261223/`, listed; item 10's READY and `todo_edit.diff` read in part). The earlier searches of s743a (at `b7c5e93`) and s748a (at `7495239`) stand; they are in their reports, which land with this set.

**2. Documents that already record the subject**, read in context: `docs/TODO_CONSOLIDATED.md:184` (the open row) and `:495` (B213); `:484` (row B202, still saying "DONE this commit" after the B35 landing `b7c5e93`); `:5` (the currency line, "at this commit" for `b7c5e93`); `docs/CHAPTER_13_AUDIT.md:366`, `:410` (only the two test/manual tools raise `new_draw.flag`) and `:412` (`run_soak_c.sh:306` as cleanup); `docs/exchange/from_beta/X-M1-ITEM21_R1_BETA_REVIEW.md:96`; `docs/exchange/from_beta/X-M1-ITEM20_R1_BETA_REVIEW.md` (now on main, byte-identical to the input copy). The two "counted twice" hits (B133 and Step 1 resume requests) are other subjects. Inputs: s743a's package, READY and changes (`fix/`), s748a's attack (`attack/`).

**3. Labels**

| Item | Label |
|---|---|
| L13 with every place of G2 | folder sync and archive ALREADY RECORDED (L13); the other places NEW (s748a G2) |
| L18: the lost triggers need no switch | skip rule ALREADY RECORDED (Beta X-M1-ITEM21 R1); this way into it NEW (s748a G1) |
| New limit L21, B1 (flag look, one draw counted twice) | `exists()` pattern ALREADY RECORDED (`CHANGES_s743a.md` part 3); the double count NEW (s748a) |
| New limit L21, B2 (pool look, a hit saved as a miss) | ALREADY RECORDED by reading (`CHANGES_s743a.md` part 3); the run NEW (s748a) |
| N1, N2, G3, N3, N4 | NEW (s748a), stated as they are |
| `run_soak_c.sh:306-313` to-do line | ALREADY RECORDED (Beta R1 Q7; READY L19; `docs/CHAPTER_13_AUDIT.md:412`); the to-do line NEW |
| Row B202 and the currency line get `b7c5e93` | ALREADY RECORDED (the B35 landing; the landing check's rule C2) |
| Changes a ruling | nothing |

**4. Not searched:** `logs/` (owner rulings), the hosts, SER8 archives, the private repository, project files not in the repository, `docs/drafts/` as a whole, and the earlier records of item 20 (`build/`, `attack1/`, `fixattack/`, `refit/`, with `READY_i20_s729a.md`), which are only in the review clone on VM101. **One search was refused:** a `/bin/grep` over `docs/drafts/*/PROOF_LIST*.md` for earlier machine choices for the proof files. The command named the two relay test files, which auto mode refuses. I stopped that step and did not retry it; the machines in `PROOF_LIST_i20.md` come from `CLAUDE.md` §3a only.

# REPORT s752a: item 20, the corrected record and the landing set

Base: `c7f34e3ba1830764c59b691a24e822f14e24f060` (first command printed `c7f34e3`).
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s752a_inputs`: clean (no output, exit 0).
STOPPED-MEMORY: none. No test ran; no program of the repository ran.
Scratch: one folder under `/tmp` (two `git archive HEAD` trees, my two text scripts, the edited to-do copy), removed at the end. Nothing cited lives there: everything cited is in this folder.
Nothing here measures hit rate.

## What was done

1. **The READY, next revision** (`READY_i20_s752a.md`). Base and line places on `c7f34e3`; `HEAD:` and `pkg:` line places marked. L13 has every place of the attack's G2 (folder sync, archive copy, lock-file close, `pending_approval.json`, cycle history; and in the daemon a failed history write or flag removal repeats the draw by itself), with the counts s748a measured. L18 now says the lost triggers need no switch, with s748a's sealed-route table. New L21 holds B1 and B2 in the attacker's words: one failed look at the draw flag makes the daemon count one draw twice; one failed look at the prediction pool saves a hit as a miss. Both are on main today and outside the package. N1, N2, G3 and N4 are stated as they are; I added N3 too (not in the brief; the lead may drop it). L19 names the lines and says "no work now". Every change, old and new: `CHANGES_r_s752a.md`.
2. **The to-do rows** (`todo_rows_s752a.md`, `todo_edit.diff`). Item 20's own row replaces the open row at line 184; a new row for B1 and B2 with the `exists()` list of `CHANGES_s743a.md` part 3 (number left open); a line for `run_soak_c.sh:306-313`, stated, no work now. Also: row B202 and the currency line still said "this commit" for the B35 landing; they now name `b7c5e93`. Without that, the landing check fails C2 on row B202. How the text meets each rule of `scripts/todo_landing_check.py`: `todo_rows_s752a.md` section 5 (by reading; the script was not run).
3. **The landing set** (`landing_paths.txt`, `package_i20_land.diff`, `PROOF_LIST_i20.md`), below.

## The landing set

**Package unchanged: yes.** `package_i20_land.diff` is byte-identical to `fix/package_i20_s743a.diff` (`cmp`). Its index lines name blobs, not a commit, and no path of the package changed between `b7c5e93` and `c7f34e3` (`git diff --stat`: six files under `docs/exchange/` only), so no byte had to change for the new base.

**Applies on HEAD: yes.** In a `git archive c7f34e3` tree outside every repository, `git apply --check --verbose` checked all five paths, and `git apply` gave the five files; `sha256sum -c` against `s743a/LANDING_HASHES.txt`: all five OK. `git apply` warns "2 lines add whitespace errors" (N4). `todo_edit.diff` also passes `git apply --check` on `c7f34e3`.

**Paths: 28.** 6 in the repository (`.gitignore`, `chapter_13_diagnostics.py`, `chapter_13_orchestrator.py`, `tests/test_c13_audit_result_g.py`, `tests/test_chapter13_previous_result.py` new, `docs/TODO_CONSOLIDATED.md`) and 22 in the record folder `docs/drafts/m1_item20_land_20261224/` (this folder's files under that name, with the cited s743a and s748a records in `s743a/` and `s748a/`). sha256 and line count of each: `landing_paths.txt`. The staging folder `docs/drafts/m1_item20_landing_set_s752a/` itself does not land; it is removed at landing (byte-check, then delete).

**Which paths `scripts/owner_land.py` takes: all 28.** Its rule is `check_governed` (`scripts/owner_land.py:536-551`): it refuses a path in `GOVERNED_FILES` (read at run time from `scripts/gate12_parity_gate.py:174-185`: `adaptive_thresholds.py`, `execution_set.py`, `hybrid_strategy.py`, five `miner/` files, `prng_registry.py`, `sieve_gpu_worker.py`), on `HAND_LANDED_FILES` (`:86`: `agents/watcher_agent.py`, `gate12_launch.sh`, `scripts/gate12_parity_gate.py`) or under `HAND_LANDED_DIRS` (`:87`: `miner/`, `agent_manifests/`). None of the 28 is. `check_entries` (`:554-589`) then asks: a `new` path must not exist in the main tree or be tracked; a `modify` path must be tracked and must change (the 22 record files and the new test are new; the other five modify, and all five change). Worktree mode copies the same paths from `~/tfm_worktrees/<name>/` (`:81`), and the record folder lands under another name than this staging folder, so the manifest mode (source to destination, with sha256) fits this set. The finisher chooses.

**Proof list:** `PROOF_LIST_i20.md`: 54 entries. A, the three owed on VM101: `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`, and alone `tests/test_hash_fields_b7_b9_b10_b11.py`. B, the package's two test files. C, 35 files that import or name a changed path (two of them, gate 22 and `W-NO-WEAKENING`, are red in NEW while the package is uncommitted, L16). D, the 14 of `docs/PROOF_CORE_LIST.md`. Machines by `CLAUDE.md` §3a.

## Open for the lead

1. **Two row numbers to place:** item 20's own row and the B1/B2 row are both written `B???`.
2. **`READY_i20_s729a.md` is not in the repository.** The landed row and READY cite it for the ten owner questions; it, and the records `build/`, `attack1/`, `fixattack/`, `refit/`, are only in the review clone on VM101 (`docs/drafts/m1_item20_beta_r1_20261223/`). Either they land too (another set, not built here) or the citation stays pointing at a file outside the repository.
3. **The landing proof record** is the finisher's. If it is a new file in the record folder, it joins `landing_paths.txt`, and the row's sentence "Landing proof by the finisher" stays true.
4. If main moves before landing, the to-do edit may need a refit (`todo_rows_s752a.md` section 5).
5. Whether to fix B1 and B2 now is the owner's choice (item 20's fix rounds are used up).

## Files in this folder

`READY_i20_s752a.md`, `CHANGES_r_s752a.md`, `todo_rows_s752a.md`, `todo_edit.diff`, `package_i20_land.diff`, `PROOF_LIST_i20.md`, `landing_paths.txt`, `REPORT_s752a.md`, `SHA256SUMS`; `s743a/` (`READY_i20_s743a.md`, `CHANGES_s743a.md`, `DELTA_FOR_ATTACK.md`, `LANDING_HASHES.txt`, `todo_row_s743a.txt`, `outputs/daemon_read_fault.txt`, `outputs/before_after.txt`, `outputs/mutants.txt`); `s748a/` (`ATTACK_s748a.md`, `outputs/daemon.txt`, `outputs/sealed_route.txt`, `outputs/sealed_who.txt`, `outputs/mutants_full.txt`). The s743a and s748a files are byte copies of the inputs. Their scripts (`.py`) are left out on purpose: an untracked `.py` reds gate 22 of the phase-4 coordinator suite.
