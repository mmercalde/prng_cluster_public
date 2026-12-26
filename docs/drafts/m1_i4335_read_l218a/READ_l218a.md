# READ l218a: items 43 and 35, the last corrections (l208a, l210a) and the "Next" line

**Verdict: BREAK 0, GAP 1, NIT 2. The set is complete and ready for the proof.** l208a's correction does what it says: a corrected history is refused at the first step that can see it, and an ordinary new draw stops nothing. One way round it is left, and it needs a person: the text of another halt names a later step, and a start there is never compared (GAP-1).

Base: `c6ed5ce` (first command), the five packages of `beneath/`, then l210a's package. Inputs: `sha256sum -c`, no fault.
Proof and scratch folders: none kept. Nothing staged or committed.
W = `agents/watcher_agent.py`, T = `tests/test_b175_step1_child_manifest.py`, both with the package.

## Prior record

**Searches:** `grep -rlE` for `STEP1_SEARCH_VERSION_CORRECTED|corrected draw history` and for `l208a|l210a|l201a`, over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: no hit (`TB_RULING_*` includes the requests). `grep -n '^| *B175 /' docs/TODO_CONSOLIDATED.md`: the row. Read: `READ_l201a.md`, `READY_l208a.md`, `REPORT_l210a.md`, the set's READY, hand page, lists and to-do edit.

| Item | Label |
|---|---|
| A search finishes on its own version | CHANGES A RULING (B175, 2026-12-19), by the owner's words of 2026-12-25, 6:09 PM; not changed here |
| After the late stop the Next line names Step 2 | ALREADY RECORDED (`READY_l208a.md`, Limits); `next_line` closes it |
| A start at a later step is never compared | ALREADY RECORDED (same) |
| Another halt's text leads a person to such a start | NEW (GAP-1) |
| NIT-1, NIT-2 | NEW |

**Not searched:** hosts, SER8, the private repository, `logs/` with the ruling files, project files outside the repository.

## What TFM can do now

- It refuses a corrected history also when the pointer could not be read at the start (W:1681-1699, W:1722-1725; T `test_pointer_unreadable_at_the_start_hides_no_correction`).
- It goes on through an ordinary new draw, and Step 6 then reads the new version (same test).
- With `next_line`: after a halt for a corrected history, the text and the printed block name Step 1 (T `test_halt_for_a_corrected_history_names_step_1`).

## 1. l208a's correction

Whole runs on made-up files with stand-ins for every child (`probe_l218a.py`, `probe_results.txt`). The pointer was gone, garbage or not readable; the three gave the same result.

| Pointer comes back at | Behind it a correction | An ordinary new draw, or nothing |
|---|---|---|
| Step 2 | Step 1 ran, then refused | Steps 1 to 6 |
| Step 3 | Steps 1, 2 ran, then refused | Steps 1 to 6 |
| Step 4 | Steps 1 to 3 ran, then refused | Steps 1 to 6 |
| never | halts before Step 4: that step needs the pointer itself | the same halt |
| Step 5 or 6 | a whole run does not get there; the look called alone refuses | the look called alone goes on |

- **Step 4's own gate reads the pointer a moment before the look can:** Step 4 runs on the corrected draws, then Step 5 is refused. No prediction is made.
- **Started again at Step 1 after the refusal:** refused again, no child started, one text. The search stays open.
- **Found late, then a second release:** the run keeps the version it found. The next run refuses a correction and goes on with a new draw, in the same process and in a new one.
- **Two runs one behind the other:** the first leaves nothing behind (`left=(None, None)`), also after a halt.
- **The window fails while the pointer is away:** if it is back in time, the next search opens on the newest version, the corrected one included. If not, WATCHER halts and opens nothing.

**Beside main.** With the switch off, a run without a pointer does not start Step 1. With it on, Steps 1 to 3 run on the search's own old draws first; that is the owner's approved change. The only place where the protection itself is weaker is GAP-1.

## 2. l210a's two test files

They still test what they tested before.

- **`tests/test_step1_random_screen.py`:** I ran its one changed gate, `G-ABBREV`: green, and red when I renamed the new option in a copy of the program. The other 23 gates and the planted faults I did not run (l210a: 24 of 24, 76 of 76).
- **`tests/test_s172_run4_routing_patch.py`:** 25 of 26. `G-UNPINNED-IDENTICAL` is open in main's own test too. I ran main's program and test in a tree without git history and compared every verdict, planted faults included: they differ only at `G-UNPINNED-SUCCESSOR`, which could not finish in that tree. No `prng_analysis.db` was left in my worktree.

## 3. `next_line`

**Good.** It applies on the package without a shift. `next_line_on_l210a.diff` is the same bytes, with the record in `tests/test_why_report_flags.py`.

In whole runs (`probe_next_results.txt`) the text and the printed block name Step 1 when the correction is found at Step 1, 2, 3 or 4. A failed Step 5 still names Step 5, a failed Step 3 still Step 3. It does not close GAP-1.

**To put it in:** apply it after `package_i43_35_land.diff`, then replace these three lines in `landing_list.txt`, and W's sum on the hand page (`e1bba409…`):

| File | sha256 | Lines |
|---|---|---|
| `agents/watcher_agent.py` | `61e27a682279d7fa31eeb4b3335d1679a20158df124816f42d22160b0fe86d77` | 6755 |
| `tests/test_b175_step1_child_manifest.py` | `b9a9d7bf522a6b3a30d3c59756e7a6fc11e6ef7b5de99860f136167b66a02258` | 1633 |
| `tests/test_why_report_flags.py` | `3e5fb3efb94cd8c1061c8b09bc3a0422ddf0fa533826a13ca9f8fc8cc4827385` | 4153 |

The diff itself then also needs a place in the set's paths, list and sums.

## 4. The set

`READ_l201a.md` and this page are in its records. Paths are 39 (40 with `PROOF_RECORD.md`). READY, hand page, list, commit message, to-do edit and sums follow. READY also states GAP-1 and says to start at Step 1 in that case. The package is unchanged (`c5cc01b8…`).

## Findings

**GAP-1. A halt before the comparison was made names a later step, and a start there is not compared.** W:2750, W:2753, W:2811, W:2813; the look itself, W:1721-1726, only knows a search that this run prepared.
- **Shown by** `NEVER BACK | correction`: the pointer is away, Steps 1 to 3 run, Step 4 is refused, the text names `--start-step 4`. The pointer comes back with a corrected history. Started at Step 4 as the text says, Steps 4 to 6 run, and Step 6 reads the corrected draws with survivors from the uncorrected ones. Any other halt in such a run does the same (a failed Step 3 names Step 3).
- **Main:** refuses at Step 1, and its text names Step 1.
- **How likely in an ordinary week:** practically never. It needs an unreadable pointer and a correction at the same time, and then a person who follows the text. Without a correction it does no harm.
- **Smallest correction, in words:** let `next_line`'s condition also name Step 1 when this run's version is still not compared (`_step1_freeze` holds a search and no version). Its test row "cannot be read, Step 6, names 6" changes with it.
- It need not hold the landing. READY now carries the instruction.

**NIT-1. No test sees whether a run forgets its search at the end.** W:1717-1718. My planted fault 4 left T green; my own probe shows it (`fault4_probe.txt`). The program is right. Correction: one line in a test that `_step1_freeze` is empty after a run.

**NIT-2. T's "never readable" case goes from Step 2 to Step 6.** A whole run stops at Step 4 already. The test is not wrong; the case that really happens has no test in the package. Correction: add Step 4 to its steps.

## Planted faults: 3 of 4 caught by T

| Fault | T |
|---|---|
| 1. Looks at Step 2 only | caught, 5 red |
| 2. A late correction is let through | caught, 6 red |
| 3. An unreadable pointer is let through at Step 6 | caught, 2 red |
| 4. The run's end does not forget the search | **not caught** (NIT-1) |

## What I ran, one file at a time

| File | Package | With `next_line` | Peak |
|---|---|---|---|
| T | 116 passed | 124 passed | 183 MB |
| `tests/test_watcher_b109_round_b.py` | 232 passed | 232 passed | 213 MB |
| `tests/test_why_report_flags.py` | 32 passed | 32 passed | 99 MB |
| `tests/test_s172_run4_routing_patch.py` | 25 of 26, as on main | not run | 185 MB |
| My probes | 74 passed | 7 passed | 179 MB |

The probes print results; they do not judge.

**Fixed paths.** `/home/michael` stands only in the routing test, `:226` and `:230`, compared as text. Pointer, version and database files are made in the test's folder: T:31-49; `test_watcher_b109_round_b.py`, `release()` and `shipped`; the rig changes into it (`test_watcher_b109_loopback.py:66`). `test_why_report_flags.py` holds such names as quoted program lines.

**Not run:** the rest of the random-screen test, `test_watcher_b109_loopback.py` (not run by anyone since l208a's change: it belongs in the proof, line 4), `test_watcher_b109_round_a.py`, `test_attack_s467a_b143_b144.py`, the suites of items 45 and 47, any real step, training or GPU job.

## Said openly

- In my first probe the read error was a stand-in that the real reader never raises, and two cases never brought the pointer back. I corrected the probe and ran it again; only the second run is reported.
- For the faults I changed W in my own worktree and put it back; compared by bytes.
- The harness asked several times for test parts to run at the same time. I kept to one test process, as the brief says.
- Nothing was refused or killed for memory.
- My worktree still holds the applied packages, uncommitted.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

43 AND 35, THE LAST READ: BREAK 0, GAP 1, NIT 2; a corrected history can pass yes (only when a person starts at the later step that another halt's text names, GAP-1); an ordinary draw stops something no; weaker than main yes (GAP-1); next_line good yes; set complete yes; ready for the proof yes; planted faults caught 3 of 4
