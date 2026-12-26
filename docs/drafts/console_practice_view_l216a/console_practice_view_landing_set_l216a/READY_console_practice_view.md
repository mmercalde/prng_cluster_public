# READY: the console's two packages as one landing set (map, layer inspector, attribution)

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1, nothing beneath.
Proof and scratch folders: none left (`/tmp/l216a_scratch`, `/tmp/l220a_scratch`, both removed).
**Corrected by l220a after l217a's read** (`records/READ_l217a.md`: BREAK 1, GAP 2, NIT 2). All five points are closed, and one fault seen in a browser. This set takes the place of l216a's.

## Prior record

- **Searches** (this worktree, `c6ed5ce`): `grep -rlisE '000.999|layer inspector|practice_attribution|attribution (view|report)|observation console'` over `docs/TB_RULING_*` (which holds the requests too), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/PROJECT_FILE_CATALOG.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/TODO_CONSOLIDATED.md`. Hits by file name only, not opened: `TB_RULING_S176_WATCHER_KPI.md`, `LEADS.md`, four files of X-ITEM6-PLAN and X-REVERSE-SIEVE. Read: `CHAT_BETA_MESSAGES_20261224.md:1157-1175`, rows B111 and B112 (their beginnings), `m1_console_landing_set_s868a/COPY_TO_SER8.md`, the runbook. These searches were run after the join, not before it. The builders' own searches are in `records/`. l220a: `grep -rliE 'SUPERSEDED|second seal'` over the same documents (hits by file name only, not opened) and `grep -nEi 'heat-left|heat-readout|colour key'` in the to-do list, `BACKLOG.md`, `LEADS.md` and the catalog (no hit); run after the corrections, not before.
- **Labels.** The attribution records in the console (owner, 2026-12-25, 6:20 PM): ALREADY RECORDED (`docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md:1157-1171`). The map and the layer inspector (owner's yes, 8:55 PM): known to me from the brief and `records/READY_l209a.md` only. Both packages: ALREADY RECORDED (`records/`). The join and the map test without another package: NEW. "The first sealed record counts": ALREADY RECORDED (`pool_contract.py:45`). l217a's five points: ALREADY RECORDED (`records/READ_l217a.md`). The jumping colour key: NEW (seen by the launcher). CHANGES A RULING: none.
- **Not searched:** the ruling files (`logs/`), the hosts, VM101, SER8, the private repository.

## What TFM can now do

On `/training`, for a practice run, a person can:

1. **Choose a finished draw** and see all 1,000 numbers by rank, with the sealed pool of 20, 100 or 300 outlined. A tapped number shows its rank, votes, raw score where saved, its pools and whether it was drawn.
2. **Choose a training** and look inside its neural net, layer by layer, with the statistics of its weights.
3. **Choose a cycle's draw** and see what the model that made the pool leaned on: each survivor's rank, seed and largest signed shares, all inputs in order, hits against misses.

Until now the map had only an invented example, the inspector only older records, and the attribution was not shown anywhere. The page only reads. What a run did not record is said in words.

I = `observation_console/ingest/import_practice.py`, S = `observation_console/serve.py`, J = `observation_console/static/app.js`, M = `tests/test_console_map_practice.py`, T = `tests/test_console_attribution_view.py`.

| Point | Where | Test |
|---|---|---|
| Only a released draw whose sealed pools all have a grade is shown; an open one is only named | I:530, `:686` | M `test_a_draw_that_is_not_released_never_appears` |
| The ranking of all numbers, only with `--rankings`; refused unless it begins with the sealed pools | I:593, `:674` | M `test_the_ranking_equals_the_sealed_pools_...`, `test_a_ranking_that_differs_...` |
| The outline comes from the sealed pool | S:930 | M `test_membership_comes_from_the_sealed_pool` |
| The map and the tapped number | J:3975, `:4023` | M `test_the_page` |
| The neural net of each training | I:734, J:4039 | M `test_the_net_of_a_training_and_what_is_not_saved` |
| Attribution of a cycle | I:480, J:3917, `:4068` | T `test_the_page_shows_a_chosen_draw` |
| "Not recorded", with the reason, where a run has no attribution | I:463, `:485`, J:4079 | T `test_what_is_missing_is_named` |
| "OVER THE LIMIT" when the cache is full, and how to make room | I:997, runbook `:39` | T `test_an_import_over_the_limit_...` |

More points and their tests: `records/READY_l209a.md`, `records/READY_l213a.md` (line numbers there have moved).

## What l220a corrected

The sealed pools stay the authoritative record (Beta's condition): the page now keeps to the graded seal in every case below.

| Point of l217a | Now | Where | Test in M |
|---|---|---|---|
| BREAK 1: a second seal that the grader refused took the place of the graded pool | A later line is skipped unless its own grade is a hit or a miss | I:549 | `test_a_second_seal_that_the_grader_refused_...`: sealed and graded with the repository's own `append_sealed` and `grade_sealed_ledger`, which answers SUPERSEDED |
| GAP 1: a changed ledger line read "still open" | "its sealed pool of 100: its ledger line does not match its grade". If a released draw has no hit or miss for a pool, that is said instead | I:561-566 | `test_a_changed_ledger_line_is_named_as_such` |
| GAP 2: no test held the raw scores to their own pool | A test only; the program was right | I:712 | `test_raw_scores_of_another_pool_are_not_shown` |
| NIT 1: a pool missing from the ledger was not named | "the ledger has no sealed pool of 300, though a grade for it exists", for a draw that still has another pool there | I:567, J:4035 | `test_a_pool_that_the_ledger_lost_is_named` |
| NIT 2: unchecked places | "Places after the sealed pool of 300 have no sealed record to compare with" | J:3983 | `test_the_page` |
| Seen in the browser: the colour key jumped below the map | The line under the map wraps within the map's width | J:4007 | none; measured in Firefox, below |

- **Red before, green now:** on l216a's program four of the thirteen tests of M fail: BREAK 1, GAP 1, NIT 1, NIT 2. GAP 2's test passes there, as it should.
- **Planted faults: 4 of 4 caught** (l217a's `plant.py`). Fault 4 is caught by the new test. For fault 2 I planted the same fault by hand, because its line now reads differently.
- **Firefox, window 1210 wide, number 731 tapped, made-up records.** Before: the map's column grew from 480 to 1142 pixels, and the colour key went from the right of the map to below it. Now: the column stays 480, the line takes four rows, and the key stays where it was. The first page (`/`) gives the same measures with both programs. There the key is below the map from the start at this width; that is as before.
- Program lines: I +19 -10, J +5 -1. M +66 -1. No other file of the package changed.

## Where the two packages met

The counts here are l216a's, before the corrections above.

Both were built on `package_l207a.diff`. I counted every added and removed line of l213a's change and of l209a's change against that ground: in the joined files **no line is missing and none was added** (the map test, below, was changed afterwards).

| File | l213a | l209a | Joined | Where they met |
|---|---|---|---|---|
| Runbook | +1 | +9 | +10 | **Same place.** Both new points stay: "How to make room", then "draws: 148 of 153" |
| J | +4 -4 | +123 -28 | +127 -32 | **Next to each other in `practiceAttribution`.** l209a replaced the choice of a draw with the shared `practiceChoice`; l213a changed the line right after it ("not taken into the console"). Both stay, J:4073-4075 |
| I | +22 -8 | +286 -5 | +308 -13 | No common line, moved places only |
| S | none | +43 -13 | +43 -13 | not met |
| `docs/O2_OBSERVATION_CONTRACT_v1_20261208.md` | none | +10 -1 | +10 -1 | not met; it now names the new route, which closes a limit of l213a's READY |
| `tests/test_console_o2_view.py` | none | +3 | +3 | not met |
| T | +65 -3 | none | +65 -3 | not met |

**One change of mine, in a test only.** M began with `import test_loop_attribution as loop`; that file comes with the attribution package and is not on main. The two stand-ins it used (`install_model`, `seal`) and the number 320 are now copied into M, word for word, without the last line of `install_model`, which the test had always blanked out. When the attribution lands, those lines exist twice, in two test files. No line of behaviour was changed.

## On main alone, and on the stack

| | On `c6ed5ce` alone | With 26, the join, 27 and the attribution |
|---|---|---|
| Applies | yes, no shift | yes, no shift, whichever comes first: both orders give the same bytes. The four touch none of these files |
| M (l216a) | 9 passed | 9 passed |
| T | 17 passed | 17 passed |
| `tests/test_console_o2_practice.py` | 17 passed | 17 passed |
| `tests/test_console_o2_view.py` | 65 passed, 2 skipped (no Chrome) | the same |
| `tests/test_console_o2_serve.py` | 88 passed | 88 passed |
| `tests/test_console_o2_cache_swap.py` | 25 passed | 25 passed |
| `tests/test_console_o2_ingest.py` | 69 passed | 69 passed |
| `tests/test_observation_console_o1.py` | 51 passed, 6 skipped (no Chrome) | the same |

This table is l216a's, before the corrections. **With the corrections, on `c6ed5ce` alone, by l220a:** M 13 passed, T 17, `o2_practice` 17, `o2_view` 65 (2 skipped), O1 51 (6 skipped), `o2_serve` 88. **Not run again:** `o2_cache_swap`, `o2_ingest`, and everything on the stack. The four stack packages touch none of these files (l216a).

One file at a time, two threads. Highest memory 0.51 GB. Longest: `cache_swap`, 128 s and 141 s.

Probes of l216a, not part of the set:
- **A run without attribution, on `c6ed5ce` alone**, with this commit's own settings file: the map with rankings, the first net, the pools and the first training are shown. The attribution part says "not recorded for 3 of 4 cycles ... this run's settings do not switch these reports on (loop_attribution: not in its watcher_policies.json, so the run was set up before they existed)", and for the fourth that it has not ended.
- **A record written just then by the stack's own loop and attribution program** (stand-ins for Steps 3, 5 and 6): the import took 3 of 3 finished cycles, and the page showed the newest, "Model: neural_net ... It ranked 320 survivors".
- **A net with a weight that is not a number** does not stop the import.
- `scripts/todo_landing_check.py --include-untracked` with the edited to-do in place: pass.

**Fixed paths:** none of the eight test files names `/home/michael/distributed_prng_analysis`. The `daily3`, ledger and seal names in M lie below its own temporary folder (`self.put` below `self.root`, `mkdtemp` in `tests/test_console_o2_practice.py:45`; M:97); so does `pool_grades.jsonl` in `test_console_o2_practice.py:88`. In the view and O1 tests, `q4_sealed_pool_grades` is the name of a panel, not a file.
**Not run:** the other lines of `PROOF_LIST_console_practice_view.md`, Chrome, the real run of tonight, the copy to SER8, items 45 and 47, any training, card or real Step 6.

## Limits

- **Tonight's run itself was not imported.** The brief forbids reading it. The stand-in for it is a made-up run. l209a tried twelve copied cycles of it (`records/READY_l209a.md`).
- The limits of l207a, l209a and l213a stand (`records/`), apart from the contract's missing route.
- Draws and nets are taken into the cache before the attribution records. When the 100 MB are full, attribution records are left out first, each by name.
- The attribution view was read by l212a, the map and the inspector by l217a. Nobody but their builders has read the corrections of l213a and l220a, nor the join.
- A draw whose pools are ALL gone from the ledger does not appear in the list; only a missing size of a draw that is still there is named.
- After an earlier import, a draw whose ledger line was changed leaves the choice list with its reason; its good record stays in the cache.

## What forbids "on", and which run turns it on

No switch. After the landing, the next import of tonight's run brings its released draws and finished nets. Its attribution stays "not recorded". That part shows something from the first practice run whose settings hold `loop_attribution: practice` (set up from a commit with the attribution landing).

## After the landing: import, copy, new start

**1. VM101, the one import command, once the run has ended.** It reads the run only and writes only `~/tfm_observation_build/practice/`. While the run still goes on, leave out `--rankings`.
```
cd ~/distributed_prng_analysis && . ~/venvs/torch/bin/activate && env -u TFM_O2_BUILD_DIR OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B observation_console/ingest/import_practice.py --rankings
```
About 0.6 GB and 4 minutes for 300 draws (l209a, computed from 148 on the Kamrui). Then the two fingerprints:
```
cut -d' ' -f1 ~/tfm_observation_build/cache_manifest.json.sha256
sha256sum < ~/tfm_observation_build/practice/SHA256SUMS | cut -d' ' -f1
```
**2. SER8, the copy:** the block in part 2 of `docs/drafts/console_o2_20261211/RUNBOOK_SER8_CACHE_l191a.md`, with both fingerprints. It is unchanged. Good: `COPY DONE`.

**3. SER8, the page's server, started anew once** (the program changed):
```
git -C ~/tfm_console_code status --short
git -C ~/tfm_console_code pull --ff-only
git -C ~/tfm_console_code log -1 --oneline
```
The first prints nothing, the last shows the landing's commit. Ctrl-C in the old server's terminal, then:
```
cd ~/tfm_console_code && python3 -B observation_console/serve.py --port 7690
```
Reload `http://127.0.0.1:7690/training`.

## Landing, by hand

24 paths (`landing_paths.txt`; new against l216a: `records/READ_l217a.md`). By hand because of `tests/fixtures/practice_attribution_l207a.zip`: `.gitignore:99` ignores `*.zip`, and `scripts/owner_land.py:708` stages with a plain `git add`. This set takes the place of `ch14_attribution_view_landing_set_l213a` and `package_l209a.diff`; neither lands beside it. The set's folder is put in place first: it is delivered under `docs/drafts/console_practice_view_l220a/` and lands under `docs/drafts/console_practice_view_l216a/`, the path that the unchanged to-do edit, the list and the commit message name. One step at a time; the owner commits and pushes:

```
cd /home/michael/distributed_prng_analysis && git status --short && git log -1 --oneline
SET=docs/drafts/console_practice_view_l216a/console_practice_view_landing_set_l216a
git apply --check -v --whitespace=error-all $SET/package_console_practice_view.diff
git apply $SET/package_console_practice_view.diff
python3 -I $SET/todo_edit_console_practice_view.py docs/TODO_CONSOLIDATED.md /tmp/todo_l216a.md --prev <landing before> --date <YYYY-MM-DD> --final
cp /tmp/todo_l216a.md docs/TODO_CONSOLIDATED.md
sha256sum -c --quiet $SET/landing_list.txt
python3 scripts/todo_landing_check.py --include-untracked
grep -v '\.zip$' $SET/landing_paths.txt | xargs -d '\n' git add --
git add -f -- tests/fixtures/practice_attribution_l207a.zip
diff <(git diff --cached --name-only | LC_ALL=C sort) <(LC_ALL=C sort $SET/landing_paths.txt) && echo "24 paths, no other"
git commit -F $SET/commit_message.txt
git push origin main && git push public main
```

`<landing before>` is `c6ed5ce` when this is the first landing behind the run, otherwise the landing before it. No shift may show at the check. After the commit, `git ls-files tests/fixtures/practice_attribution_l207a.zip` must name the file.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
