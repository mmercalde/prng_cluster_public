# X-RANDOM-CONTROL R1: Alpha review request. CODE review before landing: random control pools for practice runs, with the console's corrected words

## Prior record

**Searches run** (the lead, 2026-12-26, main `1238a39`): `grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`. Counts are files.

| Term | Files | Read for this request |
|---|---|---|
| `random_control\|random control\|control pool` | 8 | your messages 41 and 42; the others are the random sampler of Step 1 or by name only |
| `random pool\|random baseline` | 7 | by name only |
| `mathematical chance\|chance line\|baseline_p` | 5 | by name only |
| `l226a\|l229a` | 0 | |
| `B118` | 5 | by name only |

| Item | Label |
|---|---|
| Random pools sealed and graded beside TFM's in a practice run | ALREADY RECORDED as your specification: `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md:1366-1404`, messages 41 and 42. NEW as code |
| A folder of its own, behind Step 6, one master seed for each run, "not recorded" without a TFM pool | ALREADY RECORDED: your four answers of 2026-12-26, 7:47 AM, below; not on main yet |
| The console's words | ALREADY RECORDED: your text of 2026-12-26, 9:02 AM; its order is in `rec/console_words_order.md` |
| The two questions about the 20 seconds | NEW |
| Anything that changes a ruling of the owner | none found |

**Not searched:** the owner's ruling files under `logs/`, the full text of `docs/drafts/`, git history, the hosts, the private repository.

**Your four answers, shortened by the lead:** (1) a separate folder, yes, with the existing seal and grading programs, without influence on training, WATCHER or the choice of a model; (2) made and sealed right after Step 6 and before the draw is revealed, with TFM's own counts of different numbers; (3) one master seed for each practice run, recorded; a restart makes no other controls for a sealed draw; independent of the practice generator; (4) no TFM prediction: the control is "not recorded", the draw stays in the history, both are compared over the same draws, the coverage is shown by itself; all is matched by date and session, never by a file's row.

## Request

- **Review class: BEFORE COMMIT,** by your own word of 2026-12-26 ("Beta reviews the random control pool implementation before landing").
- **Base commit:** `1238a39d5db6c6ab8c2480044326f48b0e9bce9f`.
- **Under review:** `pkg/package_control_console.diff` alone, 12 files.
- **Review clone:** `/mnt/scratch/beta_copies/random-control-r1-20261226` on VM101, made by `mk_rc_beta_r1.sh` with `git clone --shared`. HEAD is the base, no remote, the package applied and not committed. Records: `docs/drafts/random_control_beta_r1_20261226/`.
- **Boundary:** write nothing but your review file. Run things in a temporary directory, on made-up data only. No Step 5, no pipeline step, no card, no real dataset, pointer, draw or ledger file. Nothing touches a rig, an outlet or the power of a machine.
- **Read by whom:** l229a built it, l231a attacked it (BREAK 0, GAP 4, NIT 4; `rec/READ_l231a.md`). l231a's own closing lines (`pkg/closing_lines_l231a.diff`) were read by the launcher only: **please read them first.** The console's words (`pkg/console_words.diff`) were written by the launcher and read by the advisor. All four parts are in the package already.

**Tests you may run on VM101,** one at a time, always with a file name. All eleven were green on SER8 on exactly this package, 2026-12-26, 10:00 to 10:13 AM:

| File | Passed | Time |
|---|---|---|
| `tests/test_practice_random_control.py` | 23 | 59 s |
| `tests/test_console_random_control.py` | 6 | 2 s |
| `tests/test_console_o2_practice.py` | 21 | 4 s |
| `tests/test_console_map_practice.py` | 13 | 7 s |
| `tests/test_console_attribution_view.py` | 17 | 4 s |
| `tests/test_practice_streams.py` | 33 | 1 s |
| `tests/test_console_o2_serve.py`, `_view.py`, `_ingest.py` | 88, 67, 75 | 6, 24, 7 s |
| `tests/test_console_o2_cache_swap.py`; `tests/test_practice_loop_item54.py` | 25; 74 | 2 minutes; 9 minutes, please leave it out |

In a copy of the clone in a temporary folder that keeps `.git`: `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TMPDIR=<temporary folder> PYTHONPATH=$PWD:$PWD/tests ~/venvs/torch/bin/python3 -m pytest -q -p no:cacheprovider <file>`. **Keep the `env -u` part.** Owed before the landing: every other test that names a changed file (48 files).

## The launcher's text, whole

**Random control pools for practice runs, with the console's corrected words. For your reading before it lands.** Package: `package_control_console.diff`, sha256 begins `c3ec324f0804`, on main `1238a39`. 12 files, 219 program lines.

**What it does, by your four answers of this morning.** In a practice run each draw gets, behind TFM's own sealed pools and before the draw is revealed, really random pools of the same sizes. They lie in a folder of their own, `predictions/random_control/`, with their own seals and grades, made by the same seal function and the same grader. One master seed for each practice run, made once from the system's randomness; the seed of each draw follows from it, the experiment, the date and the session. The sizes are TFM's counts of different numbers; the 20 lie in the 100 and the 100 in the 300. Where TFM makes no prediction, the control reads "not recorded" and TFM's coverage is shown by itself. The console shows TFM, the random control and the mathematical chance beside each other over the same draws.

**What it does not touch.** TFM's ledger, Step 6, `pool_contract.py`, `agents/watcher_loop.py` and item 26's recipe. No program that trains, decides or releases reads the folder. A real draw cannot get a control.

**Where it stands.** You approved "after Step 6". The call stands in the practice runner, as the last thing before the draw is revealed. It is behind Step 6, and a restart between TFM's seal and the reveal still makes the same control.

**What was tried.** A whole practice loop with a retrain, with the control on, off, hanging and failing: TFM's files are the same but for three random names that differ between any two runs. A second reader killed it 95 times in the middle, with the same result, and found no way to a control made after the reveal. 60,000 made-up draws: each number comes equally often. That reader found four gaps. Three are closed in this package, and the closing lines were written by the reader and read once more by the launcher: a first start that fails is tried once more and the page names the cause; a damaged line costs its own draw and not the whole run; two protections got their tests.

**The question.** The control must be made before the reveal or given up. It is given up after 20 seconds and reads "not recorded". It never stops a cycle, but a control that hangs at every draw would add up to 200 minutes to a run of 300 draws. Normally it adds about 7 minutes. 1. Is 20 seconds with "not recorded" right? 2. Should the run stop trying after three hangs in a row, with the rest "not recorded" and one line that says so? That is a few lines; nothing is built for it.

**The console's words** follow your text of 9:02 AM sentence by sentence. One place differs: the column says "reference rate" without "k/1000", because the page counts the different numbers in each pool, which can be fewer than its name says; the line above the tables explains it.

**Stated limits.** A kill was a stopped program, not a power loss. If one draw's count ever differed from TFM's, the control would be blank for all three sizes; no way to that was found in a practice run.

## Questions

Allowed answers: `NO OBJECTION`, `OBJECTION` (LIVE or THEORETICAL), `SUGGESTION`, `NEEDS EVIDENCE`.

- **Q1. Independence.** Is there a realistic way for the control, on, failing or hanging, to change TFM's pools, grades, triggers, retrain decisions or releases, or to reach a real draw? (`scripts/practice/random_control.py`; `scripts/practice/run_practice_loop.py:547-561`, `:638`, `:685`, `:713-715`)
- **Q2. Before the reveal, and the same after a restart.** Can a control be sealed after its draw is known, or can a sealed draw get other numbers? (`random_control.py`, `make_seed` and `seal`)
- **Q3. The comparison.** Are TFM, the control and the reference shown over the same draws, joined by experiment, date and session, with the coverage by itself? (`observation_console/ingest/import_practice.py`, `random_control`)
- **Q4. The time limit.** Is 20 seconds with "not recorded" right?
- **Q5. Three hangs.** Should the run stop trying after three hangs in a row, the rest "not recorded", with one line that says so?
- **Q6. The console's words,** the one place that differs included.

## Files and records

| File | +/- | Lines after | sha256 before, first 12 | sha256 after |
|---|---|---|---|---|
| `observation_console/ingest/import_practice.py` | 45/1 | 1078 | `f488789dcaa2` | `6cf17d7273a1297ebeb20a27ad8b91fef29fefa615d94abbcbfaa0969a09a74e` |
| `observation_console/serve.py` | 4/3 | 1132 | `eee95e3f9b18` | `85c7496ad6a4903f4aa296e4324b1b158ef7955648ad7ce8b0afc6237f982297` |
| `observation_console/static/app.js` | 43/12 | 4163 | `897c9e70c348` | `46587751439b170b927480eb4772c40892892c4cf9cb4c0372498d0a00e5620c` |
| `scripts/practice/random_control.py` | 131/0 | 131 | `new` | `7006e963a1c62e207f46b4934660f1f5ad008460479422aab41a78f837800f6a` |
| `scripts/practice/run_practice_loop.py` | 22/0 | 758 | `93dab6c55bbb` | `118ed26026d07b5f47abdf28a4f56627fd17a478487f8e30515960df99335561` |
| `tests/test_console_map_practice.py` | 4/1 | 392 | `2fc9ccff3f64` | `c4605ca24f5393aea2a3de1ce7e2f1a3fd677dfff34dc5a8b8bc43378781556e` |
| `tests/test_console_o2_practice.py` | 18/3 | 505 | `809eea64dce3` | `0af059edf8bc9e4dfad73baf037bff1817c793f876f0693aadb1020662231f38` |
| `tests/test_console_random_control.py` | 126/0 | 126 | `new` | `e11db9c37bdca512fc0d080e1585b9974caee34e979e766bf90e5575b43c9c8c` |
| `tests/test_practice_loop_item54.py` | 1/1 | 2182 | `bdff7eccaaf2` | `41f6e755dba555ba8271fe1415824965603f8510db73fcc898f7ec5df882d78a` |
| `tests/test_practice_random_control.py` | 275/0 | 275 | `new` | `f163336ce3f526a5f0d160865c8a700718ec7fe97dec184398b22742a91180d7` |
| `tests/test_practice_streams.py` | 3/3 | 1240 | `d315de6a6429` | `8757f2756f7ba27281679555e70a508111b6f5d08f3725cccfa622af3edddb7d` |
| `watcher_policies.json` | 5/0 | 247 | `113cd617f22d` | `1e693b620e791446e93725bb8d735b9f9a8b13ffced7dcc377b05c6d36455099` |

| Record | sha256 |
|---|---|
| `pkg/package_control_console.diff` | `c3ec324f0804049a060df0afdb0a70d4b9c6b536e188b1ddb78e08f783d76f26` |
| `pkg/package_l229a.diff` | `57563c48ebd4ee887a15d38703adcc66248692080c4f9e09034f0a7e2d0cbffb` |
| `pkg/console_three_points.diff` | `1093d9530afcf1600702405b8a05bb2b515d17d3dd4a25d1914af91fe0c40b35` |
| `pkg/console_words.diff` | `df5203083dcdb2bc63a159fb045eb4387d4c93b030ae50c64d0a57b84764204d` |
| `pkg/closing_lines_l231a.diff` | `a4945a9ab384214aae5272bd3542aae84b307c7971c97ad8235767602b94d7ef` |
| `rec/READY_l229a.md` | `97ad63dab193a36f6336ebe9ac9fae72229f80088a601fad14abe368e07aee74` |
| `rec/READ_l231a.md` | `8f6d53d26aa36dcb6fb7da7934e3f4578f8ff4f434d083213f3751c82e207980` |
| `rec/console_words_order.md` | `85ade77540d0f116ec23c4cbd87fbb257ac3a59c4f92e8cb6e23be0a0d0347e7` |

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
